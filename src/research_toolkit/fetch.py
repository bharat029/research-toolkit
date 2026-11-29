"""Fetch a web page and turn it into markdown for a model.

Extracted from the MCP fetch server (modelcontextprotocol/servers, src/fetch, MIT license), without the MCP layer,
pagination or robots.txt. HTML is extracted with Mozilla's Readability.js under Node.js, falling back to readabilipy's
pure-Python extractor (which drops link targets) when Node.js can't run it.
"""

import codecs
import functools
import ipaddress
import json
import logging
import re
import shutil
import socket
import subprocess
import threading
from pathlib import Path

import httpx
import markdownify
import readabilipy
import readabilipy.simple_json
from bs4 import BeautifulSoup, Tag
from w3lib.encoding import html_body_declared_encoding

log = logging.getLogger(name=__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36"
)
# To connect, and then for each read of the response (not the whole download).
TIMEOUT_SECONDS = 30.0
# The most body bytes read from one response, counted after decoding; a bigger page is an error, not a partial page.
MAX_RESPONSE_BYTES = 5 * 1024 * 1024
# Markdown first: a site that negotiates content serves it directly, and it's returned as is.
ACCEPT = "text/markdown, text/html;q=0.9, */*;q=0.8"
# Without this httpx would also offer zstd (installed with langsmith) and decode it with no limit on its output.
ACCEPT_ENCODING = "gzip, deflate"


class FetchError(Exception):
    """The page couldn't be fetched or read; the message says why."""


def fetch_page(url: str) -> str:
    """Fetch ``url`` and return it for a model.

    HTML becomes markdown, with the page title as a ``#`` heading on top and links as absolute URLs. Markdown served
    by the site comes back as is. Anything else (JSON, plain text, ...) comes back as it was served, after a line
    naming its content type.

    Raises:
        FetchError: the URL is invalid or refused (a non-public address), the request failed or timed out, the
            status is 400 or higher, the body is over MAX_RESPONSE_BYTES or can't be decoded, or no text could be
            extracted from the HTML.
    """
    response, body = _get(url=url)
    text = _decode_page(response=response, content=body)
    content_type = response.headers.get(key="content-type", default="")
    if _is_markdown(content_type=content_type):
        return text
    if _is_html(text=text, content_type=content_type):
        content, title = _html_to_markdown(html=text, url=str(response.url))
        if not content:
            raise FetchError(f"Failed to fetch {url}: no text could be extracted from its HTML")
        return _with_title(content=content, title=title)
    declared = content_type or "(not declared)"
    return f"Content type {declared} cannot be simplified to markdown, but here is the raw content:\n{text}"


# --- Fetching -----------------------------------------------------------------------------------------------------


def _get(url: str) -> tuple[httpx.Response, bytes]:
    """GET ``url`` (redirects followed, every hop through the address guard) and read its body under the cap."""
    too_large = f"Failed to fetch {url}: the response body is larger than the {MAX_RESPONSE_BYTES} byte limit"
    headers = {"User-Agent": USER_AGENT, "Accept": ACCEPT, "Accept-Encoding": ACCEPT_ENCODING}
    body = bytearray()
    try:
        with httpx.Client(
            headers=headers,
            timeout=TIMEOUT_SECONDS,
            follow_redirects=True,
            event_hooks={"request": [_refuse_private_destination]},
        ) as client:
            with client.stream(method="GET", url=url) as response:
                if response.status_code >= 400:
                    raise FetchError(f"Failed to fetch {url}: status code {response.status_code}")
                codings = [c.strip().lower() for c in response.headers.get(key="content-encoding", default="").split(sep=",")]
                codings = [c for c in codings if c not in ("", "identity")]
                if len(codings) > 1 or (codings and codings[0] not in ("gzip", "deflate")):
                    raise FetchError(f"Failed to fetch {url}: unsupported content encoding {', '.join(codings)}")
                # Refused before reading anything when the size is declared; otherwise the read stops at the cap.
                length = _declared_length(response=response)
                if length is not None and length > MAX_RESPONSE_BYTES:
                    raise FetchError(f"{too_large} (it declares {length} bytes)")
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) > MAX_RESPONSE_BYTES:
                        raise FetchError(too_large)
    except httpx.TimeoutException as e:
        raise FetchError(f"Failed to fetch {url}: timed out after {TIMEOUT_SECONDS:g} s: {e!r}") from e
    except (httpx.HTTPError, httpx.InvalidURL) as e:
        raise FetchError(f"Failed to fetch {url}: {e!r}") from e
    return response, bytes(body)


def _declared_length(response: httpx.Response) -> int | None:
    """The body size a response's Content-Length declares, or None without one."""
    try:
        return int(response.headers["content-length"])
    except (KeyError, ValueError):
        return None


# --- The private-address guard ------------------------------------------------------------------------------------

def _resolve_host(host: str) -> list[str]:
    """Every address the OS would hand the connection for ``host`` (IP literals included)."""
    return [str(info[4][0]) for info in socket.getaddrinfo(host=host, port=None)]


def _is_public_address(address: str) -> bool:
    """Whether ``address`` is a public unicast address, by Python's IANA tables (``is_global``, which on 3.13 also
    judges an IPv4-mapped IPv6 address by its IPv4): loopback, private, link-local and the other special ranges, and
    multicast, are refused."""
    ip = ipaddress.ip_address(address=address)
    return ip.is_global and not ip.is_multicast


def _refuse_private_destination(request: httpx.Request) -> None:
    """httpx request hook (it runs before every hop): refuse a host that resolves to a non-public address.

    The name checked is ``raw_host``, the ASCII form the transport connects to; the Unicode ``host`` would be
    re-encoded by getaddrinfo into a different name for some labels (``ß`` becomes ``ss``).
    """
    host = request.url.raw_host.decode(encoding="ascii")
    if not host:
        return
    try:
        addresses = _resolve_host(host=host)
    except socket.gaierror:
        # Unresolvable here, so the connection fails on its own.
        return
    for address in addresses:
        if not _is_public_address(address=address):
            raise FetchError(f"Refused to fetch {request.url}: {host} resolves to {address}, which is not a public address")


# --- Decoding -----------------------------------------------------------------------------------------------------


def _decode_text(response: httpx.Response, content: bytes) -> str:
    """``content`` decoded as httpx's ``response.text`` would: the header's charset, else UTF-8."""
    return content.decode(encoding=response.encoding or "utf-8", errors="replace")


def _decode_page(response: httpx.Response, content: bytes) -> str:
    """Decode a body, honoring a charset the HTML declares only in a ``<meta>`` tag.

    A byte order mark or a header charset wins. Otherwise the first 1024 bytes of an HTML (or untyped) body are
    scanned for a declaration, which w3lib resolves to a codec as browsers do; one it can't resolve is ignored.
    """
    media_type = _media_type(content_type=response.headers.get(key="content-type", default=""))
    if (
        response.charset_encoding is not None
        or media_type not in ("", "text/html", "application/xhtml+xml")
        or content.startswith((codecs.BOM_UTF8, codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    ):
        return _decode_text(response=response, content=content)
    declared = html_body_declared_encoding(html_body_str=content[:1024])
    if declared is None:
        return _decode_text(response=response, content=content)
    return content.decode(encoding=declared, errors="replace")


def _media_type(content_type: str) -> str:
    """The media type of a Content-Type header, lowercased, without its parameters."""
    return content_type.split(sep=";", maxsplit=1)[0].strip().lower()


def _is_markdown(content_type: str) -> bool:
    """Whether a Content-Type header declares markdown (``text/markdown``)."""
    return _media_type(content_type=content_type) == "text/markdown"


def _body_looks_like_html(text: str) -> bool:
    """Whether a body served with no Content-Type opens (after a BOM and whitespace) like an HTML document."""
    start = text.lstrip("\ufeff").lstrip()[:20].lower()
    return start.startswith(("<!doctype html", "<html"))


def _is_html(text: str, content_type: str) -> bool:
    content_type = content_type.lower()
    return (
        "<html" in text[:100]
        or "text/html" in content_type
        or "application/xhtml+xml" in content_type
        or (not content_type and _body_looks_like_html(text=text))
    )


# --- HTML to markdown ---------------------------------------------------------------------------------------------


def _html_to_markdown(html: str, url: str) -> tuple[str, str]:
    """The page's main content as markdown ("" when there is none) and its title ("" when it has none).

    Readability.js when Node.js can run it (links made absolute against ``url``, the page's final URL; hidden
    server-rendered content recovered), else readabilipy's pure-Python extractor.
    """
    article = extract_article(html=html, url=url)
    if article is not None:
        content, title = article
        content = _recover_hidden_content(html=html, url=url, content=content)
    else:
        content, title = _readabilipy_article(html=html)
    if not content:
        return "", title
    markdown = markdownify.markdownify(html=content, heading_style=markdownify.ATX)
    # The pure-Python extractor returns "<div></div>" for an empty page, which converts to whitespace.
    return (markdown if markdown.strip() else ""), title


def _readabilipy_article(html: str) -> tuple[str, str]:
    """readabilipy's pure-Python simplified HTML and title ("" for either it has none of)."""
    try:
        result = readabilipy.simple_json.simple_json_from_html_string(html=html, use_readability=False)
    except IndexError:
        # beautifulsoup4 >= 4.13 raises here on a page that simplifies to nothing (an SPA shell, an empty body).
        return "", ""
    return result["content"] or "", result["title"] or ""


def _hiding_declaration(declaration: str) -> bool:
    """Whether one inline-style declaration is one Readability.js treats as hidden."""
    prop, _, value = declaration.partition(":")
    value = value.lower().replace("!important", "").strip()
    return (prop.strip().lower(), value) in {("display", "none"), ("visibility", "hidden")}


def _is_hidden(tag: Tag) -> bool:
    """Whether Readability.js drops ``tag`` as invisible."""
    if tag.has_attr(key="hidden") or tag.get(key="aria-hidden") == "true":
        return True
    return any(_hiding_declaration(declaration=d) for d in str(tag.get(key="style", default="")).split(sep=";"))


# Hidden page furniture expected to stay hidden (a collapsed menu, a closed dialog).
_PAGE_CHROME_TAGS = frozenset({"nav", "header", "footer", "aside", "menu", "dialog"})
_PAGE_CHROME_ROLES = frozenset(
    {"navigation", "banner", "contentinfo", "complementary", "menu", "menubar", "dialog", "alertdialog"}
)


def _is_page_chrome(tag: Tag) -> bool:
    return tag.name in _PAGE_CHROME_TAGS or tag.get(key="role") in _PAGE_CHROME_ROLES


def _text_length(html: Tag) -> int:
    """The length of the text in ``html``, whitespace collapsed."""
    return len(" ".join(html.get_text(separator=" ").split()))


def _recover_hidden_content(html: str, url: str, content: str) -> str:
    """Re-extract a page whose content Readability.js dropped as hidden.

    Progressive server-side rendering sends a visible loading shell, then the real page in a container hidden until
    scripts run. When a hidden element (not page furniture) holds more text than the whole extraction, it's unhidden
    and Readability.js runs again; the second result is kept only if it has more text.
    """
    extracted = _text_length(html=BeautifulSoup(markup=content, features="html.parser"))
    soup = BeautifulSoup(markup=html, features="html.parser")
    larger = [
        tag
        for tag in soup.find_all(name=_is_hidden)
        # Outermost only: unhiding a container exposes what it holds.
        if not any(_is_hidden(tag=parent) for parent in tag.parents)
        and not any(_is_page_chrome(tag=t) for t in [tag, *tag.parents])
        and _text_length(html=tag) > extracted
    ]
    if not larger:
        return content
    for tag in larger:
        del tag["hidden"]
        del tag["aria-hidden"]
        tag["style"] = ";".join(d for d in str(tag.get(key="style", default="")).split(sep=";") if not _hiding_declaration(declaration=d))
    recovered = extract_article(html=str(soup), url=url)
    # None: the second run failed, so the first result stands.
    if recovered is not None and _text_length(html=BeautifulSoup(markup=recovered[0], features="html.parser")) > extracted:
        return recovered[0]
    return content


# --- The page title -----------------------------------------------------------------------------------------------

# Titles are compared word by word, ignoring case and punctuation, so "Rust" doesn't match "Trust".
_WORD = re.compile(pattern=r"[^\W_]+")
# Characters markdown or inline HTML would interpret in the heading, each escaped with a backslash.
_MARKDOWN_SPECIAL = re.compile(pattern=r"([\\`*_\[\]<>#&|~])")


def _normalized(text: str) -> str:
    """``text`` as its casefolded words, one space apart, padded with spaces for whole-word containment tests."""
    words = _WORD.findall(string=text.casefold())
    return f" {' '.join(words)} " if words else ""


def _with_title(content: str, title: str) -> str:
    """``content`` with ``title`` as a ``#`` heading on top, unless its first non-empty line already contains it.

    Readability.js drops an article heading that repeats the page title, so without this a page can come back without
    the line that says what it is.
    """
    title = " ".join(title.split())
    first = next((line for line in content.splitlines() if line.strip()), "")
    if not _normalized(text=title) or _normalized(text=title) in _normalized(text=first):
        return content
    heading = _MARKDOWN_SPECIAL.sub(repl=r"\\\1", string=title)
    return f"# {heading}\n\n{content.lstrip()}"


# --- Readability.js under Node.js ---------------------------------------------------------------------------------
# readabilipy ships Readability.js's package.json; its dependencies are installed with npm on first use (once per
# process, into readabilipy's javascript directory). Any failure returns None and the caller falls back to the
# pure-Python extractor.

EXTRACT_TIMEOUT_SECONDS = 30.0
INSTALL_TIMEOUT_SECONDS = 120.0
JS_DEPENDENCIES = ("@mozilla/readability", "jsdom")

# Reads the page on stdin and writes Readability's article as JSON (null when it finds none). Given the page's URL,
# jsdom resolves relative links and images against it (or the page's <base href>) and Readability makes them absolute.
# Run with `node -e` from the javascript directory, so require() finds its node_modules.
_READABILITY_JS = """
const { JSDOM } = require("jsdom");
const { Readability } = require("@mozilla/readability");
let html = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk) => { html += chunk; });
process.stdin.on("end", () => {
  const dom = new JSDOM(html, { url: process.argv[1] });
  process.stdout.write(JSON.stringify(new Readability(dom.window.document).parse()));
});
"""

_probe_lock = threading.Lock()


def _javascript_dir() -> Path:
    """readabilipy's javascript directory, where Readability.js's node_modules are installed."""
    return Path(readabilipy.__file__).parent / "javascript"


def _run(
    argv: list[str], timeout: float, cwd: Path, stdin: str = "", capture: bool = True
) -> subprocess.CompletedProcess[str] | None:
    """Run ``argv`` with ``stdin`` as its input, or None if it couldn't start or didn't finish within ``timeout``
    seconds (it's killed then).

    A timeout kills ``argv[0]`` only. When it started children of its own that are still running (npm.cmd runs cmd,
    which runs node), they'd hold captured output open and the call would never return, so run such a command with
    ``capture=False``.
    """
    output = subprocess.PIPE if capture else subprocess.DEVNULL
    try:
        return subprocess.run(
            args=argv,
            input=stdin,
            stdout=output,
            stderr=output,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
            timeout=timeout,
        )
    except OSError as e:
        log.warning("could not start %s: %s", argv[0], e)
    except subprocess.TimeoutExpired:
        log.warning("%s did not finish within %g s and was killed", Path(argv[0]).name, timeout)
    return None


def _dependencies_installed(jsdir: Path) -> bool:
    return all((jsdir / "node_modules" / name / "package.json").is_file() for name in JS_DEPENDENCIES)


def _install_dependencies(jsdir: Path) -> bool:
    """``npm install`` readabilipy's JavaScript dependencies; whether it worked."""
    npm = shutil.which(cmd="npm")
    if npm is None:
        log.warning(msg="npm was not found on PATH, so Readability.js can't be installed; using the pure-Python extractor")
        return False
    log.warning("installing Readability.js's dependencies with npm in %s (first use)", jsdir)
    done = _run(argv=[npm, "install", "--no-audit", "--no-fund"], timeout=INSTALL_TIMEOUT_SECONDS, cwd=jsdir, capture=False)
    if done is None:
        return False
    if done.returncode != 0 or not _dependencies_installed(jsdir=jsdir):
        log.warning(
            "npm install failed (exit %s); using the pure-Python extractor. Run `npm install` in %s to see why.",
            done.returncode,
            jsdir,
        )
        return False
    return True


def _find_node() -> str | None:
    """A Node.js ready to run Readability.js, installing its dependencies if they're missing, or None."""
    launcher = shutil.which(cmd="node")
    if launcher is None:
        log.warning(msg="Node.js was not found on PATH; using the pure-Python extractor")
        return None
    jsdir = _javascript_dir()
    # The node on PATH can be a version manager's launcher (nvm on Windows) that runs the real node.exe as a child,
    # which a timeout wouldn't kill. Asking node for its own path skips the launcher.
    done = _run(argv=[launcher, "-p", "process.execPath"], timeout=EXTRACT_TIMEOUT_SECONDS, cwd=jsdir)
    if done is None or done.returncode != 0:
        log.warning("%s didn't report its path; using the pure-Python extractor", launcher)
        return None
    if not _dependencies_installed(jsdir=jsdir) and not _install_dependencies(jsdir=jsdir):
        return None
    return done.stdout.strip()


@functools.cache
def _probe() -> str | None:
    """``_find_node``'s result, kept for the process; a failed probe isn't retried."""
    return _find_node()


def node_path() -> str | None:
    """The Node.js to run Readability.js with, or None for pure Python. Probed once per process; the lock makes
    concurrent first calls wait for one probe (and one npm install), which ``functools.cache`` alone doesn't."""
    with _probe_lock:
        return _probe()


def extract_article(html: str, url: str) -> tuple[str, str] | None:
    """Readability.js's article HTML and title for ``html`` served from ``url`` ("" for either it finds none of), or
    None when it's unavailable or failed."""
    node = node_path()
    if node is None:
        return None
    done = _run(argv=[node, "-e", _READABILITY_JS, url], timeout=EXTRACT_TIMEOUT_SECONDS, cwd=_javascript_dir(), stdin=html)
    if done is None:
        log.warning(msg="Readability.js was stopped; using the pure-Python extractor for this page")
        return None
    if done.returncode != 0:
        log.warning(
            "Readability.js failed (exit %s); using the pure-Python extractor for this page:\n%s",
            done.returncode,
            done.stderr,
        )
        return None
    try:
        article = json.loads(s=done.stdout)
    except ValueError:
        log.warning(msg="Readability.js wrote unreadable output; using the pure-Python extractor for this page")
        return None
    # Readability.parse() returns null for a page with no article.
    if not isinstance(article, dict):
        return "", ""
    return article.get("content") or "", article.get("title") or ""
