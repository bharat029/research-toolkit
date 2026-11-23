"""Fetch a web page and turn it into markdown for a model.

Extracted from the MCP fetch server (modelcontextprotocol/servers, src/fetch, MIT license), without the MCP layer,
pagination or robots.txt. HTML is extracted with Mozilla's Readability.js under Node.js, falling back to readabilipy's
pure-Python extractor (which drops link targets) when Node.js can't run it.
"""

import codecs
import ipaddress
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import zlib
from collections.abc import Generator
from contextlib import contextmanager
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import httpx
import markdownify
import readabilipy
import readabilipy.simple_json
from bs4 import BeautifulSoup, Tag

log = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36"
)
# To connect, and then for each read of the response (not the whole download).
TIMEOUT_SECONDS = 30.0
# The most body bytes read from one response, counted after decoding; a bigger page is an error, not a partial page.
MAX_RESPONSE_BYTES = 5 * 1024 * 1024
# Markdown first: a site that negotiates content serves it directly, and it's returned as is.
ACCEPT = "text/markdown, text/html;q=0.9, */*;q=0.8"
# The only codings decoded, both with bounded output (see _BoundedInflater).
ACCEPT_ENCODING = "gzip, deflate"


class FetchError(Exception):
    """The page couldn't be fetched or read; the message says why."""


def fetch_page(url: str) -> str:
    """Fetch ``url`` and return it for a model.

    HTML becomes markdown, with the page title as a ``#`` heading on top. Markdown served by the site comes back as
    is. Anything else (JSON, plain text, ...) comes back as it was served, after a line naming its content type.

    Raises:
        FetchError: the URL is invalid or refused (a non-public address), the request failed or timed out, the
            status is 400 or higher, the body is over MAX_RESPONSE_BYTES or can't be decoded, or no text could be
            extracted from the HTML.
    """
    response, body = _get(url)
    text = _decode_page(response, body)
    content_type = response.headers.get("content-type", "")
    if _is_markdown(content_type):
        return text
    if _is_html(text, content_type):
        content = _html_to_markdown(_absolute_links(text, str(response.url)))
        if not content:
            raise FetchError(f"Failed to fetch {url}: no text could be extracted from its HTML")
        return _with_page_title(text, content)
    declared = content_type or "(not declared)"
    return f"Content type {declared} cannot be simplified to markdown, but here is the raw content:\n{text}"


# --- Fetching -----------------------------------------------------------------------------------------------------


def _get(url: str) -> tuple[httpx.Response, bytes]:
    """GET ``url`` (redirects followed, every hop through the address guard) and read its body under the cap."""
    too_large = f"Failed to fetch {url}: the response body is larger than the {MAX_RESPONSE_BYTES} byte limit"
    headers = {"User-Agent": USER_AGENT, "Accept": ACCEPT, "Accept-Encoding": ACCEPT_ENCODING}
    try:
        with httpx.Client(
            headers=headers,
            timeout=TIMEOUT_SECONDS,
            event_hooks={"request": [_refuse_private_destination]},
        ) as client:
            with _stream_get(client, url) as response:
                if response.status_code >= 400:
                    raise FetchError(f"Failed to fetch {url}: status code {response.status_code}")
                # Refused before reading anything when the size is declared; otherwise the read stops at the cap.
                length = _declared_length(response)
                if length is not None and length > MAX_RESPONSE_BYTES:
                    raise FetchError(f"{too_large} (it declares {length} bytes)")
                body, truncated = _read_capped(response, MAX_RESPONSE_BYTES)
                if truncated:
                    raise FetchError(too_large)
    except httpx.TimeoutException as e:
        raise FetchError(f"Failed to fetch {url}: timed out after {TIMEOUT_SECONDS:g} s: {e!r}") from e
    except (httpx.HTTPError, httpx.InvalidURL) as e:
        raise FetchError(f"Failed to fetch {url}: {e!r}") from e
    return response, body


@contextmanager
def _stream_get(client: httpx.Client, url: str) -> Generator[httpx.Response]:
    """GET ``url`` with redirects followed, yielding the final response unread.

    httpx's own redirect handling reads each redirect's body whole, so a redirect with an endless body would get round
    the cap; here each hop is closed unread. The request hooks still run before every hop.
    """
    response = client.send(client.build_request("GET", url), stream=True, follow_redirects=False)
    try:
        hops = 0
        while response.next_request is not None:
            hops += 1
            if hops > client.max_redirects:
                raise httpx.TooManyRedirects("Exceeded maximum allowed redirects.", request=response.next_request)
            next_request = response.next_request
            response.close()
            response = client.send(next_request, stream=True, follow_redirects=False)
        yield response
    finally:
        response.close()


def _declared_length(response: httpx.Response) -> int | None:
    """The body size a response's Content-Length declares, or None without one."""
    try:
        return int(response.headers["content-length"])
    except (KeyError, ValueError):
        return None


class _BoundedInflater:
    """Incremental gzip or deflate decoding whose output per call is bounded.

    httpx inflates each network chunk whole, so one small chunk of a compression bomb could allocate far past the cap
    before any check saw it. zlib's ``max_length`` stops each call at the room left instead.
    """

    def __init__(self, coding: str) -> None:
        self._gzip = coding in ("gzip", "x-gzip")
        self._first = True
        self._z = zlib.decompressobj(zlib.MAX_WBITS | 16 if self._gzip else zlib.MAX_WBITS)

    @property
    def unconsumed_tail(self) -> bytes:
        return self._z.unconsumed_tail

    @property
    def eof(self) -> bool:
        return self._z.eof

    def decompress(self, data: bytes, max_length: int) -> bytes:
        try:
            out = self._z.decompress(data, max_length)
        except zlib.error as e:
            if self._first and not self._gzip:
                # Servers often send deflate raw, without zlib's wrapper; httpx retries the same way.
                self._first = False
                self._z = zlib.decompressobj(-zlib.MAX_WBITS)
                return self.decompress(data, max_length)
            raise httpx.DecodingError(f"Error decoding the response body: {e}")
        self._first = False
        return out

    def flush(self) -> bytes:
        return self._z.flush()


def _inflater_for(response: httpx.Response) -> _BoundedInflater | None:
    """The decoder a response's Content-Encoding needs, or None for none.

    Any coding other than a single gzip or deflate (br, zstd, a chain) is refused rather than decoded without a bound.
    """
    codings = [coding.strip().lower() for coding in response.headers.get("content-encoding", "").split(",")]
    codings = [coding for coding in codings if coding not in ("", "identity")]
    if not codings:
        return None
    if len(codings) == 1 and codings[0] in ("gzip", "x-gzip", "deflate"):
        return _BoundedInflater(codings[0])
    raise httpx.DecodingError(f"Unsupported content encoding {', '.join(codings)}: only {ACCEPT_ENCODING} are decoded")


def _read_capped(response: httpx.Response, limit: int) -> tuple[bytes, bool]:
    """Read a streamed body, stopping once it passes ``limit`` bytes: the body (at most ``limit`` bytes) and whether
    it was cut short."""
    inflater = _inflater_for(response)
    body = bytearray()
    for raw in response.iter_raw():
        pending = raw
        while pending:
            room = limit - len(body)
            if inflater is None:
                out, pending = pending[: room + 1], b""
            else:
                out = inflater.decompress(pending, room + 1)
                pending = inflater.unconsumed_tail
            body += out
            if len(body) > limit:
                return bytes(body[:limit]), True
            if inflater is not None and inflater.eof:
                # The compressed stream is complete; whatever follows it isn't part of the body.
                return bytes(body), False
    if inflater is not None:
        body += inflater.flush()
    if len(body) > limit:
        return bytes(body[:limit]), True
    return bytes(body), False


# --- The private-address guard ------------------------------------------------------------------------------------

def _resolve_host(host: str) -> list[str]:
    """Every address the OS would hand the connection for ``host`` (IP literals included)."""
    return [str(info[4][0]) for info in socket.getaddrinfo(host, None)]


def _is_public_address(address: str) -> bool:
    """Whether ``address`` is a public unicast address, by Python's IANA tables (``is_global``, which on 3.13 also
    judges an IPv4-mapped IPv6 address by its IPv4): loopback, private, link-local and the other special ranges, and
    multicast, are refused."""
    ip = ipaddress.ip_address(address)
    return ip.is_global and not ip.is_multicast


def _refuse_private_destination(request: httpx.Request) -> None:
    """httpx request hook (it runs before every hop): refuse a host that resolves to a non-public address.

    The name checked is ``raw_host``, the ASCII form the transport connects to; the Unicode ``host`` would be
    re-encoded by getaddrinfo into a different name for some labels (``ß`` becomes ``ss``).
    """
    host = request.url.raw_host.decode("ascii")
    if not host:
        return
    try:
        addresses = _resolve_host(host)
    except socket.gaierror:
        # Unresolvable here, so the connection fails on its own.
        return
    for address in addresses:
        if not _is_public_address(address):
            raise FetchError(f"Refused to fetch {request.url}: {host} resolves to {address}, which is not a public address")


# --- Decoding -----------------------------------------------------------------------------------------------------


def _decode_text(response: httpx.Response, content: bytes) -> str:
    """``content`` decoded as httpx's ``response.text`` would: the header's charset, else UTF-8."""
    return content.decode(response.encoding or "utf-8", errors="replace")


class _MetaCharset(HTMLParser):
    """Finds the first ``<meta>`` that declares a charset."""

    def __init__(self) -> None:
        super().__init__()
        self.declared: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "meta" or self.declared is not None:
            return
        values = {name: (value or "").strip() for name, value in attrs}
        if values.get("charset"):
            self.declared = values["charset"]
        elif values.get("http-equiv", "").lower() == "content-type":
            found = re.search(r"""charset\s*=\s*["']?\s*([^\s"';]+)""", values.get("content", ""), re.IGNORECASE)
            if found:
                self.declared = found.group(1)


def _decode_page(response: httpx.Response, content: bytes) -> str:
    """Decode a body, honoring a charset the HTML declares only in a ``<meta>`` tag.

    A byte order mark or a header charset wins. Otherwise the first 1024 bytes of an HTML (or untyped) body are
    scanned for a declaration; one Python doesn't know, or that isn't an ASCII-compatible web text encoding, is
    ignored.
    """
    media_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if (
        response.charset_encoding is not None
        or media_type not in ("", "text/html", "application/xhtml+xml")
        or content.startswith((codecs.BOM_UTF8, codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    ):
        return _decode_text(response, content)
    scan = _MetaCharset()
    # Latin-1 maps every byte to one character, so an ASCII declaration reads the same whatever the real encoding.
    scan.feed(content[:1024].decode("latin-1"))
    if scan.declared is None:
        return _decode_text(response, content)
    try:
        name = codecs.lookup(scan.declared).name
        # A UTF-16/32 declaration in an ASCII-compatible document can't be true, so it's read as UTF-8.
        if name.startswith(("utf-16", "utf-32")):
            name = "utf-8"
        if name in ("idna", "punycode", "unicode-escape", "raw-unicode-escape"):
            return _decode_text(response, content)
        # A declaration found in ASCII bytes is only believable for an ASCII-compatible encoding.
        probe = b"\t\n\r" + bytes(range(0x20, 0x7F))
        if probe.decode(name) != probe.decode("ascii"):
            return _decode_text(response, content)
        return content.decode(name, errors="replace")
    except (LookupError, ValueError):
        return _decode_text(response, content)


def _is_markdown(content_type: str) -> bool:
    """Whether a Content-Type header declares markdown (``text/markdown``)."""
    return content_type.split(";", 1)[0].strip().lower() == "text/markdown"


def _body_looks_like_html(text: str) -> bool:
    """Whether a body served with no Content-Type opens (after a BOM and whitespace) like an HTML document."""
    start = text.lstrip("﻿").lstrip()[:20].lower()
    return start.startswith(("<!doctype html", "<html"))


def _is_html(text: str, content_type: str) -> bool:
    content_type = content_type.lower()
    return (
        "<html" in text[:100]
        or "text/html" in content_type
        or "application/xhtml+xml" in content_type
        or (not content_type and _body_looks_like_html(text))
    )


# --- HTML to markdown ---------------------------------------------------------------------------------------------


def _absolute_links(html: str, url: str) -> str:
    """``html`` with every link and image address made absolute, so the model can fetch and cite them as they are.

    Resolved against the page's ``<base href>`` when it has one, else ``url`` (the final URL, after redirects). A link
    to a section of the same page (``#...``) is left as it is.
    """
    soup = BeautifulSoup(html, "html.parser")
    base = soup.find("base", href=True)
    if isinstance(base, Tag):
        url = urljoin(url, str(base["href"]))
    for tag in soup.find_all(["a", "img"]):
        attribute = "href" if tag.name == "a" else "src"
        value = str(tag.get(attribute, "")).strip()
        if value and not value.startswith("#"):
            tag[attribute] = urljoin(url, value)
    return str(soup)


def _html_to_markdown(html: str) -> str:
    """The page's main content as markdown, or "" when there is none.

    Readability.js when Node.js can run it (with hidden server-rendered content recovered), else readabilipy's
    pure-Python extractor.
    """
    article = extract_article(html)
    if article is not None:
        article = _recover_hidden_content(html, article)
    else:
        article = _readabilipy_content(html)
    if not article:
        return ""
    content = markdownify.markdownify(article, heading_style=markdownify.ATX)
    # The pure-Python extractor returns "<div></div>" for an empty page, which converts to whitespace.
    return content if content.strip() else ""


def _readabilipy_content(html: str) -> str:
    """readabilipy's pure-Python simplified HTML, or "" when it has none."""
    try:
        result = readabilipy.simple_json.simple_json_from_html_string(html, use_readability=False)
    except IndexError:
        # beautifulsoup4 >= 4.13 raises here on a page that simplifies to nothing (an SPA shell, an empty body).
        return ""
    return result["content"] or ""


def _hiding_declaration(declaration: str) -> bool:
    """Whether one inline-style declaration is one Readability.js treats as hidden."""
    prop, _, value = declaration.partition(":")
    value = value.lower().replace("!important", "").strip()
    return (prop.strip().lower(), value) in {("display", "none"), ("visibility", "hidden")}


def _is_hidden(tag: Tag) -> bool:
    """Whether Readability.js drops ``tag`` as invisible."""
    if tag.has_attr("hidden") or tag.get("aria-hidden") == "true":
        return True
    return any(_hiding_declaration(d) for d in str(tag.get("style", "")).split(";"))


# Hidden page furniture expected to stay hidden (a collapsed menu, a closed dialog).
_PAGE_CHROME_TAGS = frozenset({"nav", "header", "footer", "aside", "menu", "dialog"})
_PAGE_CHROME_ROLES = frozenset(
    {"navigation", "banner", "contentinfo", "complementary", "menu", "menubar", "dialog", "alertdialog"}
)


def _is_page_chrome(tag: Tag) -> bool:
    return tag.name in _PAGE_CHROME_TAGS or tag.get("role") in _PAGE_CHROME_ROLES


def _text_length(html: Tag) -> int:
    """The length of the text in ``html``, whitespace collapsed."""
    return len(" ".join(html.get_text(" ").split()))


def _recover_hidden_content(html: str, content: str) -> str:
    """Re-extract a page whose content Readability.js dropped as hidden.

    Progressive server-side rendering sends a visible loading shell, then the real page in a container hidden until
    scripts run. When a hidden element (not page furniture) holds more text than the whole extraction, it's unhidden
    and Readability.js runs again; the second result is kept only if it has more text.
    """
    extracted = _text_length(BeautifulSoup(content, "html.parser"))
    soup = BeautifulSoup(html, "html.parser")
    larger = [
        tag
        for tag in soup.find_all(_is_hidden)
        # Outermost only: unhiding a container exposes what it holds.
        if not any(_is_hidden(parent) for parent in tag.parents)
        and not _is_page_chrome(tag)
        and not any(_is_page_chrome(parent) for parent in tag.parents)
        and _text_length(tag) > extracted
    ]
    if not larger:
        return content
    for tag in larger:
        del tag["hidden"]
        del tag["aria-hidden"]
        tag["style"] = ";".join(d for d in str(tag.get("style", "")).split(";") if not _hiding_declaration(d))
    recovered = extract_article(str(soup))
    # None: the second run failed, so the first result stands.
    if recovered is not None and _text_length(BeautifulSoup(recovered, "html.parser")) > extracted:
        return recovered
    return content


# --- The page title -----------------------------------------------------------------------------------------------

# Titles are compared word by word, ignoring case and punctuation, so "Rust" doesn't match "Trust".
_WORD = re.compile(r"[^\W_]+")
# Characters markdown or inline HTML would interpret in the heading, each escaped with a backslash.
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]<>#&|~])")


def _normalized(text: str) -> str:
    """``text`` as its casefolded words, one space apart, padded with spaces for whole-word containment tests."""
    words = _WORD.findall(text.casefold())
    return f" {' '.join(words)} " if words else ""


def _starts_tag(char: str) -> bool:
    return char.isascii() and (char.isalpha() or char in "/!?")


def _visible(line: str) -> str:
    """The text a reader sees on one markdown line: link destinations and HTML tags dropped, code spans kept.

    One pass, so a long line with an unterminated ``](``, ``<`` or backtick costs linear time.
    """
    out: list[str] = []
    missing: set[str] = set()
    i, end = 0, len(line)
    while i < end:
        if line[i] == "\\" and i + 1 < end:
            out.append(line[i + 1])
            i += 2
            continue
        for opener, closer, keep in (("`", "`", True), ("<", ">", False), ("](", ")", False)):
            if closer in missing or not line.startswith(opener, i):
                continue
            if opener == "<" and not _starts_tag(line[i + 1 : i + 2]):
                continue
            j = line.find(closer, i + len(opener))
            if j == -1:
                missing.add(closer)
                continue
            out.append(line[i + len(opener) : j] if keep else " ")
            i = j + 1
            break
        else:
            out.append(line[i])
            i += 1
    return "".join(out)


def _title_text(candidate: str) -> str:
    # A trailing "¶" is a permalink that isn't marked up as one.
    return " ".join(candidate.split()).rstrip("¶").strip()


def _page_title(html: str) -> str | None:
    """The page's title, or None: ``og:title``; the first ``<h1>`` when ``<title>`` holds it (``<title>`` then only
    adds the site name); ``<title>``; the first ``<h1>``."""
    soup = BeautifulSoup(html, "html.parser")
    og = soup.find("meta", attrs={"property": "og:title"})
    og_title = _title_text(str(og.get("content", ""))) if isinstance(og, Tag) else ""
    title = _title_text(soup.title.get_text(" ")) if soup.title else ""
    h1 = soup.find("h1")
    heading = ""
    if isinstance(h1, Tag):
        # Sphinx appends a permalink anchor to each heading.
        for link in h1.find_all("a", class_="headerlink"):
            link.decompose()
        heading = _title_text(h1.get_text(" "))
    heading_in_title = bool(_normalized(heading)) and _normalized(heading) in _normalized(title)
    if og_title:
        return og_title
    if heading_in_title:
        return heading
    return title or heading or None


def _opens_with_title(content: str, title: str) -> bool:
    """Whether the markdown's first non-empty line already carries the title (the whole title, or a heading the title
    holds)."""
    first = next((line for line in content.splitlines() if line.strip()), "")
    line, wanted = _normalized(_visible(first)), _normalized(title)
    if not line or not wanted:
        return False
    if wanted in line:
        return True
    return first.lstrip().startswith("#") and line in wanted


def _with_page_title(html: str, content: str) -> str:
    """``content`` with the page's title as a ``#`` heading on top, unless it already opens with it.

    Readability.js drops an article heading that repeats the document title, so without this a page can come back
    without the line that says what it is.
    """
    title = _page_title(html)
    if title is None or _opens_with_title(content, title):
        return content
    heading = _MARKDOWN_SPECIAL.sub(r"\\\1", title)
    return f"# {heading}\n\n{content.lstrip()}"


# --- Readability.js under Node.js ---------------------------------------------------------------------------------
# Runs readabilipy's ExtractArticle.js in a subprocess under a timeout, killing the whole process tree on timeout.
# readabilipy ships only its package.json, so the JavaScript dependencies are installed with npm on first use (once
# per process, into readabilipy's own javascript directory). Any failure returns None and the caller falls back to
# the pure-Python extractor.

EXTRACT_TIMEOUT_SECONDS = 30.0
INSTALL_TIMEOUT_SECONDS = 120.0
VERSION_TIMEOUT_SECONDS = 10.0
KILL_TIMEOUT_SECONDS = 5.0
MIN_NODE_MAJOR = 14
JS_DEPENDENCIES = ("@mozilla/readability", "jsdom", "minimist")

_probe_lock = threading.Lock()
_probed = False
_node: str | None = None


def _javascript_dir() -> Path:
    """readabilipy's javascript directory: ExtractArticle.js and node_modules."""
    return Path(readabilipy.__file__).parent / "javascript"


def _kill_tree(proc: subprocess.Popen[str]) -> None:
    """Kill ``proc`` and everything it started (npm runs node; npm.cmd runs cmd)."""
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=KILL_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.SubprocessError):
            # The direct child is still killed below.
            pass
    else:
        try:
            # start_new_session made the child a process-group leader.
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.kill()


def _run(argv: list[str], timeout: float, cwd: Path | None = None) -> subprocess.CompletedProcess[str] | None:
    """Run ``argv``, or None if it couldn't start or didn't finish within ``timeout`` seconds (it's killed then)."""
    try:
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            # POSIX only: its own process group, so a timeout can kill what it starts as well.
            start_new_session=True,
        )
    except OSError as e:
        log.warning("could not start %s: %s", argv[0], e)
        return None
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        # Reap the child without draining its pipes: a descendant that survived the kill can hold them open forever.
        try:
            proc.wait(timeout=KILL_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            pass
        log.warning("%s did not finish within %g s and was killed", Path(argv[0]).name, timeout)
        return None
    return subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)


def _node_major(version: str) -> int | None:
    """The major version in ``node -v`` output (``v24.1.0``), or None."""
    head = version.strip().lstrip("v").split(".", 1)[0]
    return int(head) if head.isdigit() else None


def _dependencies_installed(jsdir: Path) -> bool:
    return all((jsdir / "node_modules" / name / "package.json").is_file() for name in JS_DEPENDENCIES)


def _install_dependencies(jsdir: Path) -> bool:
    """``npm install`` readabilipy's JavaScript dependencies; whether it worked."""
    npm = shutil.which("npm")
    if npm is None:
        log.warning("npm was not found on PATH, so Readability.js can't be installed; using the pure-Python extractor")
        return False
    log.warning("installing Readability.js's dependencies with npm in %s (first use)", jsdir)
    done = _run([npm, "install", "--no-audit", "--no-fund"], timeout=INSTALL_TIMEOUT_SECONDS, cwd=jsdir)
    if done is None:
        return False
    if done.returncode != 0 or not _dependencies_installed(jsdir):
        log.warning("npm install failed (exit %s); using the pure-Python extractor:\n%s", done.returncode, done.stderr)
        return False
    return True


def _find_node() -> str | None:
    """A Node.js ready to run ExtractArticle.js, installing its dependencies if they're missing, or None."""
    node = shutil.which("node")
    if node is None:
        log.warning("Node.js was not found on PATH; using the pure-Python extractor")
        return None
    done = _run([node, "-v"], timeout=VERSION_TIMEOUT_SECONDS)
    major = _node_major(done.stdout) if done and done.returncode == 0 else None
    if major is None or major < MIN_NODE_MAJOR:
        log.warning("Node.js >= %d is needed for Readability.js; using the pure-Python extractor", MIN_NODE_MAJOR)
        return None
    jsdir = _javascript_dir()
    if not _dependencies_installed(jsdir) and not _install_dependencies(jsdir):
        return None
    return node


def node_path() -> str | None:
    """The Node.js to run Readability.js with, or None for pure Python. Probed once per process, under a lock, so
    concurrent first calls run one npm install between them; a failed probe isn't retried."""
    global _probed, _node
    with _probe_lock:
        if not _probed:
            _node = _find_node()
            _probed = True
        return _node


def extract_article(html: str) -> str | None:
    """Readability.js's article HTML for ``html`` ("" when it finds none), or None when it's unavailable or failed."""
    node = node_path()
    if node is None:
        return None
    jsdir = _javascript_dir()
    with tempfile.TemporaryDirectory(prefix="research-toolkit-fetch-", ignore_cleanup_errors=True) as tmp:
        page = Path(tmp, "page.html")
        result = Path(tmp, "article.json")
        page.write_text(html, encoding="utf-8")
        done = _run(
            [node, str(jsdir / "ExtractArticle.js"), "-i", str(page), "-o", str(result)],
            timeout=EXTRACT_TIMEOUT_SECONDS,
            cwd=jsdir,
        )
        if done is None:
            log.warning("Readability.js was stopped; using the pure-Python extractor for this page")
            return None
        if done.returncode != 0 or not result.is_file():
            log.warning(
                "Readability.js failed (exit %s); using the pure-Python extractor for this page:\n%s",
                done.returncode,
                done.stderr,
            )
            return None
        try:
            article = json.loads(result.read_text(encoding="utf-8"))
        except ValueError:
            log.warning("Readability.js wrote unreadable output; using the pure-Python extractor for this page")
            return None
    # Readability.parse() returns null for a page with no article.
    content = article.get("content") if isinstance(article, dict) else None
    return content if isinstance(content, str) else ""
