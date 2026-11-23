"""Tests for research_toolkit.fetch, ported from the MCP fetch server's tests (MIT license).

HTTP is served by FakeWeb through httpx.MockTransport and DNS by FakeWeb.resolve, so nothing touches the network.
Tests marked node_readability run the real Readability.js under Node.js.
"""

import gzip
import ipaddress
import socket
import subprocess
import sys
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
import readabilipy.simple_json
from bs4 import BeautifulSoup

from research_toolkit import fetch
from research_toolkit.fetch import FetchError, fetch_page

PAGE = "https://example.com/page"
# A globally routable address (documentation ranges aren't global, so the guard would refuse them).
PUBLIC_IP = "93.184.215.14"
NOT_SIMPLIFIED = f"Failed to fetch {PAGE}: no text could be extracted from its HTML"
RAW_PLAIN = "Content type text/plain cannot be simplified to markdown, but here is the raw content:\n"

ARTICLE_HTML = """<html><head><title>Test Page</title></head><body>
<article>
<h1>Hello World</h1>
<p>This is a <a href="https://example.com/x">link</a> in a test paragraph
with enough words to count as the main content of the page.</p>
<h2>Sub heading</h2>
<p>More text here.</p>
</article>
</body></html>"""

Responder = httpx.Response | Callable[[httpx.Request], httpx.Response]


@dataclass
class FakeWeb:
    """URL -> response, used as the transport of every httpx.Client, plus a fake DNS."""

    routes: dict[str, Responder] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)
    # hostname -> addresses; an empty list makes the name unresolvable.
    dns: dict[str, list[str]] = field(default_factory=dict)
    lookups: list[str] = field(default_factory=list)

    def add(self, url: str, response: Responder) -> None:
        self.routes[url] = response

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        responder = self.routes.get(str(request.url))
        if responder is None:
            response = httpx.Response(404, content=b"no route in FakeWeb")
        elif isinstance(responder, httpx.Response):
            response = responder
        else:
            response = responder(request)
        # Served unread, as from the network: a fresh response over the same stream holds the bytes as given.
        return httpx.Response(
            response.status_code, headers=response.headers, stream=response.stream, extensions=response.extensions
        )

    def urls(self) -> list[str]:
        return [str(r.url) for r in self.requests]

    def resolve(self, host: str) -> list[str]:
        self.lookups.append(host)
        try:
            return [str(ipaddress.ip_address(host))]
        except ValueError:
            pass
        addresses = self.dns.get(host, [PUBLIC_IP])
        if not addresses:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return addresses


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> FakeWeb:
    fake = FakeWeb()
    real_client = httpx.Client

    def factory(**kwargs: Any) -> httpx.Client:
        return real_client(transport=httpx.MockTransport(fake.handle), **kwargs)

    monkeypatch.setattr(fetch.httpx, "Client", factory)
    monkeypatch.setattr(fetch, "_resolve_host", fake.resolve)
    return fake


@pytest.fixture
def node_readability() -> None:
    """Require the Readability.js path: the two extractors produce different markdown."""
    if fetch.node_path() is None:
        pytest.fail("Node.js (and npm, or readabilipy's installed JavaScript) must be on PATH")


@pytest.fixture
def python_readability(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the pure-Python fallback, as when Node.js can't run Readability.js."""
    monkeypatch.setattr(fetch, "node_path", lambda: None)


def plain(body: str, status: int = 200) -> httpx.Response:
    return httpx.Response(status, content=body.encode(), headers={"content-type": "text/plain"})


def html(body: str) -> httpx.Response:
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/html"})


def fetch_error(url: str = PAGE) -> str:
    with pytest.raises(FetchError) as caught:
        fetch_page(url)
    return str(caught.value)


# --- Requests -----------------------------------------------------------------------------------------------------


def test_request_headers(web: FakeWeb) -> None:
    web.add(PAGE, plain("ok"))
    fetch_page(PAGE)
    [request] = web.requests
    assert request.headers["user-agent"] == fetch.USER_AGENT
    assert request.headers["user-agent"].startswith("Mozilla/5.0 ")
    assert request.headers["accept"] == "text/markdown, text/html;q=0.9, */*;q=0.8"
    assert request.headers["accept-encoding"] == "gzip, deflate"


def test_timeout_reaches_every_redirect_hop(web: FakeWeb) -> None:
    web.add(PAGE, httpx.Response(302, headers={"location": "https://example.com/b"}))
    web.add("https://example.com/b", plain("ok"))
    assert fetch_page(PAGE) == f"{RAW_PLAIN}ok"
    assert [r.extensions["timeout"] for r in web.requests] == [
        {"connect": 30.0, "read": 30.0, "write": 30.0, "pool": 30.0}
    ] * 2


@pytest.mark.parametrize("status", [400, 404, 500, 503])
def test_http_error_status(web: FakeWeb, status: int) -> None:
    web.add(PAGE, plain("nope", status=status))
    assert fetch_error() == f"Failed to fetch {PAGE}: status code {status}"


def test_connection_error(web: FakeWeb) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    web.add(PAGE, refuse)
    assert fetch_error() == f"Failed to fetch {PAGE}: ConnectError('connection refused')"


def test_timeout_error(web: FakeWeb) -> None:
    def hang(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    web.add(PAGE, hang)
    assert fetch_error() == f"Failed to fetch {PAGE}: timed out after 30 s: ReadTimeout('timed out')"


@pytest.mark.parametrize("url", ["not a url", "ftp://example.com/file", "https://"])
def test_invalid_url(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    # httpx's real transport, which refuses these before connecting (the mock transport accepts any URL).
    monkeypatch.setattr(fetch, "_resolve_host", lambda _: [PUBLIC_IP])
    assert fetch_error(url).startswith(f"Failed to fetch {url}: ")


# --- Content handling ---------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("node_readability")
def test_html_is_extracted_to_markdown(web: FakeWeb) -> None:
    web.add(PAGE, html(ARTICLE_HTML))
    text = fetch_page(PAGE)
    assert "[link](https://example.com/x)" in text
    assert "## Sub heading" in text
    assert "<article>" not in text


LINKS_HTML = """<html><head><title>Intro</title></head><body><article>
<h1>Intro</h1>
<p>Read the <a href="/pdf/1">paper</a>, the <a href="next.html">next page</a>, the <a href="../api/">API</a>,
the <a href="#install">install section</a>, <a href="https://other.org/x">another site</a>
and <a href="mailto:a@example.org">mail us</a>. This paragraph has enough words to be the page's main content.</p>
<p><img src="img/fig.png" alt="figure"></p>
</article></body></html>"""


@pytest.mark.usefixtures("node_readability")
def test_relative_links_are_made_absolute_against_the_final_url(web: FakeWeb) -> None:
    final = "https://docs.example.org/guide/intro.html"
    web.add(PAGE, httpx.Response(301, headers={"location": final}))
    web.add(final, html(LINKS_HTML))
    text = fetch_page(PAGE)
    assert "[paper](https://docs.example.org/pdf/1)" in text
    assert "[next page](https://docs.example.org/guide/next.html)" in text
    assert "[API](https://docs.example.org/api/)" in text
    assert "[install section](#install)" in text
    assert "[another site](https://other.org/x)" in text
    assert "[mail us](mailto:a@example.org)" in text
    assert "![figure](https://docs.example.org/guide/img/fig.png)" in text


def test_base_href_wins_over_the_page_url() -> None:
    page = '<html><head><base href="/v2/"></head><body><a href="intro.html">x</a><img src="a.png"></body></html>'
    soup = BeautifulSoup(fetch._absolute_links(page, "https://example.com/v1/page"), "html.parser")
    assert soup.a is not None and soup.a["href"] == "https://example.com/v2/intro.html"
    assert soup.img is not None and soup.img["src"] == "https://example.com/v2/a.png"


@pytest.mark.usefixtures("node_readability")
def test_html_tag_in_body_overrides_content_type(web: FakeWeb) -> None:
    web.add(
        PAGE,
        httpx.Response(200, content=ARTICLE_HTML.encode(), headers={"content-type": "application/octet-stream"}),
    )
    assert "[link](https://example.com/x)" in fetch_page(PAGE)


ARTICLE_BODY = """<head><title>Test Page</title></head><body>
<article>
<h1>Hello World</h1>
<p>This is a <a href="https://example.com/x">link</a> in a test paragraph
with enough words to count as the main content of the page.</p>
<h2>Sub heading</h2>
<p>More text here.</p>
</article>
</body>"""


def headerless(body: str) -> httpx.Response:
    response = httpx.Response(200, content=body.encode())
    assert "content-type" not in response.headers
    return response


def assert_simplified(text: str) -> None:
    assert "[link](https://example.com/x)" in text
    assert "## Sub heading" in text
    assert "<article>" not in text


@pytest.mark.usefixtures("node_readability")
@pytest.mark.parametrize(
    "body",
    [
        pytest.param(f"<!DOCTYPE html>\n{ARTICLE_BODY}", id="doctype-upper"),
        pytest.param(f"<!doctype html>{ARTICLE_BODY}", id="doctype-lower"),
        pytest.param(f"﻿\n  <!DocType HTML>\n{ARTICLE_BODY}", id="bom-and-whitespace"),
        # More leading whitespace than the 100-character "<html" window.
        pytest.param(f"{' ' * 120}<HTML>{ARTICLE_BODY}</HTML>", id="long-indent"),
    ],
)
def test_html_without_content_type_is_simplified(web: FakeWeb, body: str) -> None:
    web.add(PAGE, headerless(body))
    assert_simplified(fetch_page(PAGE))


@pytest.mark.usefixtures("node_readability")
@pytest.mark.parametrize(
    "content_type", ["application/xhtml+xml", "application/xhtml+xml; charset=utf-8", "Text/HTML; charset=UTF-8"]
)
def test_html_media_types_are_simplified(web: FakeWeb, content_type: str) -> None:
    # The body carries no "<html" tag, so only the header can make it HTML.
    web.add(PAGE, httpx.Response(200, content=ARTICLE_BODY.encode(), headers={"content-type": content_type}))
    assert_simplified(fetch_page(PAGE))


@pytest.mark.parametrize(
    "body",
    [
        '{"key": "value", "snake_case": "*starred*"}',
        "[1, 2, 3]",
        "just some plain_text with *asterisks*\nand a second line",
        "a,b,c\n1,2,3\n",
        "",
    ],
    ids=["json-object", "json-array", "plain-text", "csv", "empty"],
)
def test_non_html_without_content_type_is_returned_raw(web: FakeWeb, body: str) -> None:
    web.add(PAGE, headerless(body))
    assert fetch_page(PAGE) == (
        f"Content type (not declared) cannot be simplified to markdown, but here is the raw content:\n{body}"
    )


def test_non_html_is_returned_raw_with_its_type(web: FakeWeb) -> None:
    body = '{"key": "value"}'
    web.add(PAGE, httpx.Response(200, content=body.encode(), headers={"content-type": "application/json"}))
    assert fetch_page(PAGE) == (
        f"Content type application/json cannot be simplified to markdown, but here is the raw content:\n{body}"
    )


def test_doctype_alone_does_not_override_a_declared_content_type(web: FakeWeb) -> None:
    body = f"<!doctype html>{ARTICLE_BODY}"
    web.add(PAGE, plain(body))
    assert fetch_page(PAGE) == f"{RAW_PLAIN}{body}"


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("﻿<!doctype html><p>x</p>", True),
        ("﻿\n  <!DocType HTML>\n<p>x</p>", True),
        ("﻿ \t\r\n<HTML><p>x</p></HTML>", True),
        ('﻿{"key": "value"}', False),
        ("﻿plain text", False),
        ("", False),
    ],
)
def test_body_looks_like_html(body: str, expected: bool) -> None:
    assert fetch._body_looks_like_html(body) is expected


# --- Markdown negotiation -----------------------------------------------------------------------------------------

# Opens with an "<html" mention inside the first 100 characters, which the HTML sniff would otherwise take for a page.
MARKDOWN = "# Title\n\nUse an `<html>` tag at the top.\n\n- one\n- two\n"


@pytest.mark.parametrize("content_type", ["text/markdown", "text/markdown; charset=utf-8", "Text/Markdown"])
def test_markdown_is_returned_as_is(web: FakeWeb, content_type: str) -> None:
    web.add(PAGE, httpx.Response(200, content=MARKDOWN.encode(), headers={"content-type": content_type}))
    assert fetch_page(PAGE) == MARKDOWN


@pytest.mark.usefixtures("python_readability")
def test_html_from_a_site_that_ignores_accept_is_simplified(web: FakeWeb) -> None:
    web.add(PAGE, html(ARTICLE_HTML))
    text = fetch_page(PAGE)
    assert "cannot be simplified" not in text
    assert "<article>" not in text
    assert "Hello World" in text


@pytest.mark.parametrize(
    ("content_type", "expected"),
    [
        ("text/markdown", True),
        (" text/markdown ; variant=GFM", True),
        ("text/markdownish", False),
        ("text/x-markdown", False),
        ("text/plain", False),
        ("", False),
    ],
)
def test_is_markdown(content_type: str, expected: bool) -> None:
    assert fetch._is_markdown(content_type) is expected


# --- Extractors ---------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("node_readability")
def test_html_that_cannot_be_simplified(web: FakeWeb) -> None:
    web.add(PAGE, html("<html><head><title>Shell</title></head><body></body></html>"))
    assert fetch_error() == NOT_SIMPLIFIED


@pytest.mark.usefixtures("python_readability")
def test_html_falls_back_to_pure_python(web: FakeWeb) -> None:
    # Headings survive but link targets are dropped.
    web.add(PAGE, html(ARTICLE_HTML))
    text = fetch_page(PAGE)
    assert "## Sub heading" in text
    assert "This is a link in a test paragraph" in text
    assert "https://example.com/x" not in text


@pytest.mark.usefixtures("python_readability")
def test_empty_html_cannot_be_simplified_in_pure_python(web: FakeWeb) -> None:
    # The pure-Python extractor returns "<div></div>", which converts to whitespace.
    web.add(PAGE, html("<html><body></body></html>"))
    assert fetch_error() == NOT_SIMPLIFIED


# Client-rendered, nothing to extract; beautifulsoup4 >= 4.13 raises IndexError inside readabilipy on it.
SPA_SHELL = """<!doctype html><html><head><meta charset="utf-8">
<script type="module" src="/assets/index.js"></script></head>
<body><div id="root"></div></body></html>"""


@pytest.mark.usefixtures("python_readability")
@pytest.mark.parametrize("page", [SPA_SHELL, "<html><body></body></html>", ""])
def test_empty_tree_in_pure_python(page: str) -> None:
    assert fetch._html_to_markdown(page) == ""


@pytest.mark.usefixtures("python_readability")
def test_spa_shell_cannot_be_simplified(web: FakeWeb) -> None:
    web.add(PAGE, html(SPA_SHELL))
    assert fetch_error() == NOT_SIMPLIFIED


def test_unavailable_readability_js_falls_back_to_python(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch, "extract_article", lambda _: None)
    text = fetch._html_to_markdown(ARTICLE_HTML)
    assert "This is a link in a test paragraph" in text
    assert "https://example.com/x" not in text


def test_a_failed_second_run_keeps_the_first_result(monkeypatch: pytest.MonkeyPatch) -> None:
    page = "<html><body><p>short shell</p><div hidden><p>" + "long hidden content " * 20 + "</p></div></body></html>"
    results = iter(["<p>short shell</p>", None])
    monkeypatch.setattr(fetch, "extract_article", lambda _: next(results))
    assert fetch._html_to_markdown(page).strip() == "short shell"


# Japanese text and U+2010 have no cp1252 encoding (a Western-locale Windows' default).
JA_HEADING = "日本語の見出し"
JA_PARAGRAPH = "これは本文の段落です。読みやすさの抽出が主な内容として選ぶのに十分な長さの文章をここに書いています。"
HYPHENATED = "non‐breaking"
JA_ARTICLE = f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><title>{JA_HEADING}</title></head>
<body><article>
<h1>{JA_HEADING}</h1>
<p>{JA_PARAGRAPH}</p>
<p>A <a href="https://example.jp/x">link</a> and a {HYPHENATED} word.</p>
</article></body></html>"""


@pytest.mark.usefixtures("node_readability")
@pytest.mark.parametrize("body", [JA_ARTICLE, f"﻿{JA_ARTICLE}"], ids=["japanese", "japanese-with-bom"])
def test_non_cp1252_page_is_simplified(web: FakeWeb, body: str) -> None:
    web.add(
        PAGE, httpx.Response(200, content=body.encode("utf-8"), headers={"content-type": "text/html; charset=utf-8"})
    )
    text = fetch_page(PAGE)
    assert JA_PARAGRAPH in text
    assert HYPHENATED in text
    assert "[link](https://example.jp/x)" in text


# --- Hidden server-rendered content -------------------------------------------------------------------------------

SSR_ARTICLE = """<article><h1>Developer Concepts</h1>
<p>Everything you need to integrate the framework: guides, concepts and
references for developers and architects, rendered on the server.</p>
<h2>Install</h2>
<p>Install the package and initialize your first project. The command line
handles project setup and configuration automatically.</p></article>"""


def ssr_page(hiding: str) -> str:
    # A visible shell, then the content, hidden until scripts run.
    return f"""<html><head><title>Docs</title></head><body>
<div class="shell"><p>Unified framework for full-stack applications</p></div>
<div {hiding}>{SSR_ARTICLE}</div></body></html>"""


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every HTML string an extractor is asked to simplify (Readability.js runs that happened, and pure Python)."""
    seen: list[str] = []
    original_js = fetch.extract_article
    original_py = readabilipy.simple_json.simple_json_from_html_string

    def spy_js(page: str) -> str | None:
        result = original_js(page)
        if result is not None:
            seen.append(page)
        return result

    def spy_py(page: str, **kwargs: Any) -> Any:
        seen.append(page)
        return original_py(page, **kwargs)

    monkeypatch.setattr(fetch, "extract_article", spy_js)
    monkeypatch.setattr(readabilipy.simple_json, "simple_json_from_html_string", spy_py)
    return seen


@pytest.mark.usefixtures("node_readability")
@pytest.mark.parametrize(
    "hiding",
    [
        'style="position:absolute;top:-9999px;display:none"',
        "hidden",
        'style="display: NONE !important"',
        'style="display:none !IMPORTANT"',
    ],
)
def test_hidden_ssr_content_is_recovered(web: FakeWeb, calls: list[str], hiding: str) -> None:
    web.add(PAGE, html(ssr_page(hiding)))
    text = fetch_page(PAGE)
    assert "## Install" in text
    assert "rendered on the server" in text
    assert "configuration automatically" in text
    # Extracted once as is, then once with the container unhidden.
    assert len(calls) == 2


@pytest.mark.usefixtures("node_readability")
@pytest.mark.parametrize("hiding", ['style="visibility: hidden"', 'aria-hidden="true"'])
def test_newer_readability_hidings_come_back_too(web: FakeWeb, hiding: str) -> None:
    web.add(PAGE, html(ssr_page(hiding)))
    assert "rendered on the server" in fetch_page(PAGE)


@pytest.mark.usefixtures("node_readability")
def test_page_with_small_hidden_element_is_extracted_once(web: FakeWeb, calls: list[str]) -> None:
    web.add(PAGE, html(f'<html><body>{SSR_ARTICLE}<div style="display:none">Copied to clipboard</div></body></html>'))
    text = fetch_page(PAGE)
    assert "rendered on the server" in text
    assert "Copied to clipboard" not in text
    assert len(calls) == 1


@pytest.mark.usefixtures("node_readability")
@pytest.mark.parametrize(
    ("opening", "closing"),
    [
        ("<nav hidden>", "</nav>"),
        ('<div role="navigation" hidden>', "</div>"),
        ("<nav><div hidden>", "</div></nav>"),
        ('<header><div style="display:none">', "</div></header>"),
        ('<div role="complementary"><div hidden>', "</div></div>"),
    ],
)
def test_hidden_navigation_is_left_hidden(web: FakeWeb, calls: list[str], opening: str, closing: str) -> None:
    links = "".join(f'<li><a href="/p{i}">Navigation link number {i}</a></li>' for i in range(30))
    web.add(
        PAGE,
        html(f"<html><body><p>A short page with one visible paragraph.</p>{opening}<ul>{links}</ul>{closing}</body></html>"),
    )
    text = fetch_page(PAGE)
    assert "one visible paragraph" in text
    assert "Navigation link" not in text
    assert len(calls) == 1


@pytest.mark.usefixtures("node_readability")
def test_second_run_is_kept_only_when_it_gains_text(web: FakeWeb, calls: list[str]) -> None:
    # Readability.js discards a <select> even when visible, so unhiding it gains nothing.
    options = "".join(f"<option>Option number {i}</option>" for i in range(30))
    web.add(
        PAGE,
        html(
            "<html><body><p>A short page with one visible paragraph.</p>"
            f"<div hidden><select>{options}</select></div></body></html>"
        ),
    )
    text = fetch_page(PAGE)
    assert "one visible paragraph" in text
    assert "Option number" not in text
    assert len(calls) == 2


@pytest.mark.usefixtures("python_readability")
def test_pure_python_fallback_keeps_hidden_content_in_one_run(web: FakeWeb, calls: list[str]) -> None:
    web.add(PAGE, html(ssr_page("hidden")))
    assert "rendered on the server" in fetch_page(PAGE)
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("element", "hidden"),
    [
        ('<div style="display:none">', True),
        ('<div style="color: red; Display : None ;">', True),
        ('<div style="visibility:hidden !important">', True),
        ('<div style="visibility:hidden !Important">', True),
        ("<div hidden>", True),
        ('<div aria-hidden="true">', True),
        ("<div>", False),
        ('<div style="display:block">', False),
        ('<div style="visibility: visible">', False),
        ('<div style="display:none-ish">', False),
        ('<div aria-hidden="false">', False),
    ],
)
def test_is_hidden_follows_readability(element: str, hidden: bool) -> None:
    tag = BeautifulSoup(f"{element}text</div>", "html.parser").div
    assert tag is not None
    assert fetch._is_hidden(tag) is hidden


# --- Charset ------------------------------------------------------------------------------------------------------

JAPANESE = "日本語のページです"
RUSSIAN = "Привет, мир"
KOREAN = "안녕하세요 세계"
CHINESE = "你好，世界"


def document(meta: str, text: str) -> str:
    return f"<html><head>{meta}<title>t</title></head><body><p>{text}</p></body></html>"


def decode(body: bytes, content_type: str | None = "text/html") -> str:
    headers = {} if content_type is None else {"content-type": content_type}
    response = httpx.Response(200, content=body, headers=headers)
    return fetch._decode_page(response, body)


@pytest.mark.parametrize(
    ("meta", "encoding", "text"),
    [
        ('<meta charset="Shift_JIS">', "shift_jis", JAPANESE),
        ("<meta charset=windows-1251>", "cp1251", RUSSIAN),
        ("<META CHARSET='euc-kr'>", "euc_kr", KOREAN),
        ('<meta charset="GBK" />', "gbk", CHINESE),
        ('<meta http-equiv="Content-Type" content="text/html; charset=Shift_JIS">', "shift_jis", JAPANESE),
        ("<meta http-equiv='content-type' content='text/html;charset=windows-1251'>", "cp1251", RUSSIAN),
    ],
)
def test_a_charset_declared_only_in_the_html_is_honored(meta: str, encoding: str, text: str) -> None:
    assert text in decode(document(meta, text).encode(encoding))


def test_a_declared_charset_is_honored_without_a_content_type_header() -> None:
    body = document('<meta charset="Shift_JIS">', JAPANESE).encode("shift_jis")
    assert JAPANESE in decode(body, content_type=None)


def test_xhtml_content_type_is_scanned() -> None:
    body = document('<meta charset="windows-1251">', RUSSIAN).encode("cp1251")
    assert RUSSIAN in decode(body, content_type="application/xhtml+xml")


@pytest.mark.usefixtures("node_readability")
def test_the_extracted_markdown_is_decoded_too(web: FakeWeb) -> None:
    web.add(PAGE, html_bytes(document('<meta charset="Shift_JIS">', JAPANESE).encode("shift_jis")))
    assert JAPANESE in fetch_page(PAGE)


def html_bytes(body: bytes) -> httpx.Response:
    return httpx.Response(200, content=body, headers={"content-type": "text/html"})


def test_a_header_charset_wins_over_the_html_declaration() -> None:
    body = document('<meta charset="Shift_JIS">', RUSSIAN).encode("cp1251")
    assert RUSSIAN in decode(body, content_type="text/html; charset=windows-1251")


def test_a_byte_order_mark_wins_over_the_html_declaration() -> None:
    body = b"\xef\xbb\xbf" + document('<meta charset="Shift_JIS">', JAPANESE).encode("utf-8")
    assert JAPANESE in decode(body)


def test_a_declaration_on_a_non_html_body_is_ignored() -> None:
    body = document('<meta charset="windows-1251">', JAPANESE).encode("utf-8")
    assert JAPANESE in decode(body, content_type="text/plain")
    assert JAPANESE in decode(body, content_type='text/plain; name="page.html"')


@pytest.mark.parametrize(
    "head",
    [
        '<!-- <meta charset="windows-1251"> --><meta charset="utf-8">',
        "<!-- <meta charset=windows-1251> -->",
        '<meta data-charset="windows-1251" charset="utf-8">',
        '<meta data-charset="windows-1251">',
        '<meta name="description" content="text/html; charset=windows-1251">',
        '<meta http-equiv="refresh" content="5; charset=windows-1251">',
        '<meta charset="">',
        '<meta http-equiv="Content-Type" content="text/html">',
        '<meta charset="utf\x008">',
        '<meta charset="utf-8"><meta charset="windows-1251">',
    ],
)
def test_text_that_is_not_a_declaration_leaves_utf8_alone(head: str) -> None:
    assert JAPANESE in decode(document(head, JAPANESE).encode("utf-8"))


def test_a_declaration_after_other_tags_and_comments_is_found() -> None:
    head = (
        '<!-- <meta charset="utf-8"> --><link rel="icon" href="/i.png">'
        '<meta name="viewport" content="width=device-width"><meta charset=Shift_JIS>'
    )
    assert JAPANESE in decode(document(head, JAPANESE).encode("shift_jis"))


def test_a_declaration_past_the_first_1024_bytes_is_ignored() -> None:
    padding = "<!-- " + "x" * 1100 + " -->"
    body = f"<html><head>{padding}<meta charset=windows-1251></head><body><p>{JAPANESE}</p></body></html>".encode()
    assert JAPANESE in decode(body)


@pytest.mark.parametrize(
    "declared",
    [
        "no-such-charset",
        "x-user-defined",
        "base64",
        "rot13",
        "undefined",
        "unicode_escape",
        "raw_unicode_escape",
        "idna",
        "punycode",
        "utf-7",
        "cp037",
        "cp1140",
        "hz",
    ],
)
def test_an_unusable_declared_charset_falls_back_to_utf8(declared: str) -> None:
    marker = JAPANESE + " \\u0041 +AEI-"
    body = document(f'<meta charset="{declared}">', marker).encode("utf-8")
    assert f"<p>{marker}</p>" in decode(body)


@pytest.mark.parametrize("declared", ["utf-16", "UTF-16LE", "utf-32"])
def test_a_utf16_or_utf32_declaration_is_read_as_utf8(declared: str) -> None:
    assert JAPANESE in decode(document(f'<meta charset="{declared}">', JAPANESE).encode("utf-8"))


# --- Page title ---------------------------------------------------------------------------------------------------

# A Sphinx page: <title> adds the site name to the <h1>, which carries a "#" permalink.
SPHINX_BODY = "<p>These are the changes in pandas 2.1.0, with a long enough body. " * 8
SPHINX_PAGE = f"""<!DOCTYPE html>
<html><head><title>What’s new in 2.1.0 (Aug 30, 2023) — pandas documentation</title></head>
<body><article>
<h1>What’s new in 2.1.0 (Aug 30, 2023)<a class="headerlink" href="#x">#</a></h1>
{SPHINX_BODY}</p>
</article></body></html>"""


@pytest.mark.usefixtures("node_readability")
def test_readability_js_result_gains_the_dropped_title(web: FakeWeb) -> None:
    web.add(PAGE, html(SPHINX_PAGE))
    text = fetch_page(PAGE)
    assert text.startswith("# What’s new in 2.1.0 (Aug 30, 2023)\n\n")
    assert text.count("What’s new in 2.1.0") == 1
    assert "These are the changes in pandas 2.1.0" in text


@pytest.mark.usefixtures("python_readability")
def test_python_result_is_not_given_a_second_title(web: FakeWeb) -> None:
    web.add(PAGE, html(SPHINX_PAGE))
    text = fetch_page(PAGE)
    assert not text.startswith("# ")
    assert "What’s new in 2.1.0" in text


@pytest.mark.parametrize(
    ("page", "expected"),
    [
        ('<head><meta property="og:title" content=" Social  title "><title>T</title></head><h1>T</h1>', "Social title"),
        ("<title>Heading | Site</title><h1>Heading</h1>", "Heading"),
        ("<title>Document title</title><h1>Something else</h1>", "Document title"),
        ("<title>Doc ¶</title>", "Doc"),
        ("<body><h1>Only heading</h1></body>", "Only heading"),
        ('<meta property="og:title" content=""><title> </title><h1>H</h1>', "H"),
        ("<body><p>No title</p></body>", None),
        ("<title></title><h1><a class='headerlink'>#</a></h1>", None),
    ],
)
def test_page_title(page: str, expected: str | None) -> None:
    assert fetch._page_title(page) == expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("Body text.\n", "# Title Here\n\nBody text.\n"),
        ("\n\nBody text.\n", "# Title Here\n\nBody text.\n"),
        ("# Title Here\n\nBody.", "# Title Here\n\nBody."),
        ("\n## title here ¶\n\nBody.", "\n## title here ¶\n\nBody."),
        ("<p>Title Here — Site</p>Skip\n", "<p>Title Here — Site</p>Skip\n"),
        ("# Title\n\nBody.", "# Title\n\nBody."),
        ("Title\n\nBody.", "# Title Here\n\nTitle\n\nBody."),
        ("---\n\nBody.", "# Title Here\n\n---\n\nBody."),
        ("[Source](https://example.com/title-here)\n", "# Title Here\n\n[Source](https://example.com/title-here)\n"),
        ("<a href='title-here'>x</a>\n", "# Title Here\n\n<a href='title-here'>x</a>\n"),
        ("[Title Here](https://example.com)\n", "[Title Here](https://example.com)\n"),
    ],
)
def test_with_page_title(content: str, expected: str) -> None:
    assert fetch._with_page_title("<title>Title Here</title>", content) == expected


def test_with_page_title_leaves_an_untitled_page_alone() -> None:
    assert fetch._with_page_title("<p>x</p>", "Body.") == "Body."


@pytest.mark.parametrize(
    ("title", "content"),
    [("Rust", "Trust the compiler."), ("Go", "Algorithms make this possible."), ("Rust Guide", "# Rust Gui\n")],
)
def test_partial_words_do_not_match(title: str, content: str) -> None:
    assert fetch._with_page_title(f"<title>{title}</title>", content) == f"# {title}\n\n{content}"


def test_code_span_contents_count_as_visible() -> None:
    content = "# The `<input>` element\n\nBody."
    assert fetch._with_page_title("<title>The &lt;input&gt; element</title>", content) == content


@pytest.mark.parametrize(
    ("title_html", "content"),
    [
        ("Comparing x &lt; 5 and y &gt; 3", "# Comparing x < 5 and y > 3\n\nBody."),
        ("Using &lt;T&gt;", "# Using \\<T\\>\n\nBody."),
    ],
)
def test_literal_angle_brackets_count_as_visible(title_html: str, content: str) -> None:
    assert fetch._with_page_title(f"<title>{title_html}</title>", content) == content


@pytest.mark.parametrize("opener", ["](", "<a", "`", "\\"])
def test_unterminated_markup_on_a_long_first_line(opener: str) -> None:
    # Linear in the line's length: a quadratic scan of 200,000 openers wouldn't finish in time.
    content = opener * 200_000
    assert fetch._with_page_title("<title>Title Here</title>", content) == f"# Title Here\n\n{content}"


@pytest.mark.parametrize(
    ("title_html", "heading"),
    [
        ("Using &lt;T&gt;", "# Using \\<T\\>"),
        ("__init__ and *args", "# \\_\\_init\\_\\_ and \\*args"),
        ("[Draft] R&amp;D #3 `x` | a~b \\ c", "# \\[Draft\\] R\\&D \\#3 \\`x\\` \\| a\\~b \\\\ c"),
    ],
)
def test_heading_escapes_markdown_and_html(title_html: str, heading: str) -> None:
    assert fetch._with_page_title(f"<title>{title_html}</title>", "Body.") == f"{heading}\n\nBody."


def test_title_with_no_word_characters_is_not_matched() -> None:
    assert fetch._with_page_title("<title>—</title>", "Body.") == "# —\n\nBody."


# --- Response size cap --------------------------------------------------------------------------------------------

CAP = 1000
# Doesn't divide CAP, so the cap falls inside a chunk.
CHUNK = 300


@pytest.fixture
def small_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch, "MAX_RESPONSE_BYTES", CAP)


class Body:
    """A streamed body of CHUNK-byte chunks, ``total`` bytes or endless."""

    def __init__(self, total: int | None = None, fill: bytes = b"a") -> None:
        self.total = total
        self.fill = fill
        self.chunks_sent = 0

    def stream(self) -> Iterator[bytes]:
        left = self.total
        while left is None or left > 0:
            size = CHUNK if left is None else min(CHUNK, left)
            self.chunks_sent += 1
            yield self.fill * size
            if left is not None:
                left -= size


def streamed(body: Body, **headers: str) -> httpx.Response:
    """A response with no Content-Length (chunked), unless one is passed."""
    return httpx.Response(200, content=body.stream(), headers={"content-type": "text/plain", **headers})


def too_large(declared: int | None = None) -> str:
    message = f"Failed to fetch {PAGE}: the response body is larger than the {CAP} byte limit"
    return message if declared is None else f"{message} (it declares {declared} bytes)"


def test_the_cap_is_five_mebibytes() -> None:
    assert fetch.MAX_RESPONSE_BYTES == 5 * 1024 * 1024


@pytest.mark.usefixtures("small_cap")
def test_a_body_of_exactly_the_cap_is_returned_whole(web: FakeWeb) -> None:
    web.add(PAGE, streamed(Body(CAP, b"b")))
    assert fetch_page(PAGE) == f"{RAW_PLAIN}{'b' * CAP}"


@pytest.mark.usefixtures("small_cap")
def test_a_declared_body_of_exactly_the_cap_is_returned_whole(web: FakeWeb) -> None:
    web.add(PAGE, httpx.Response(200, content=b"c" * CAP, headers={"content-type": "text/plain"}))
    assert fetch_page(PAGE) == f"{RAW_PLAIN}{'c' * CAP}"


@pytest.mark.usefixtures("small_cap")
def test_a_body_one_byte_over_the_cap_is_refused(web: FakeWeb) -> None:
    web.add(PAGE, streamed(Body(CAP + 1)))
    assert fetch_error() == too_large()


@pytest.mark.usefixtures("small_cap")
def test_an_endless_body_stops_being_read_at_the_cap(web: FakeWeb) -> None:
    body = Body()
    web.add(PAGE, streamed(body))
    assert fetch_error() == too_large()
    # The chunk that crosses the cap is the last one taken.
    assert body.chunks_sent == CAP // CHUNK + 1


@pytest.mark.usefixtures("small_cap")
def test_a_declared_length_over_the_cap_is_refused_unread(web: FakeWeb) -> None:
    body = Body()
    web.add(PAGE, streamed(body, **{"content-length": str(CAP + 1)}))
    assert fetch_error() == too_large(declared=CAP + 1)
    assert body.chunks_sent == 0


@pytest.mark.usefixtures("small_cap")
def test_an_unparsable_content_length_falls_back_to_the_streamed_cap(web: FakeWeb) -> None:
    web.add(PAGE, streamed(Body(), **{"content-length": "lots"}))
    assert fetch_error() == too_large()


@pytest.mark.usefixtures("small_cap")
def test_the_cap_counts_decompressed_bytes(web: FakeWeb) -> None:
    compressed = gzip.compress(b"a" * (CAP * 10))
    assert len(compressed) < CAP
    web.add(PAGE, encoded(compressed, "gzip"))
    assert fetch_error() == too_large()


@pytest.mark.usefixtures("small_cap")
def test_a_redirect_body_is_not_read(web: FakeWeb) -> None:
    body = Body()
    web.add(PAGE, httpx.Response(302, content=body.stream(), headers={"location": "https://example.com/final"}))
    web.add("https://example.com/final", plain("done"))
    assert fetch_page(PAGE) == f"{RAW_PLAIN}done"
    assert body.chunks_sent == 0
    assert web.urls() == [PAGE, "https://example.com/final"]


def test_a_redirect_loop_is_refused(web: FakeWeb) -> None:
    web.add(PAGE, httpx.Response(302, headers={"location": PAGE}))
    assert "TooManyRedirects" in fetch_error()
    # The first request and the 20 redirects httpx allows by default.
    assert len(web.requests) == 21


def encoded(body: bytes, coding: str) -> httpx.Response:
    # Over a stream, not content=, which httpx would decode while building the response.
    return httpx.Response(
        200, stream=httpx.ByteStream(body), headers={"content-type": "text/plain", "content-encoding": coding}
    )


def raw_deflate(data: bytes) -> bytes:
    compressor = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    return compressor.compress(data) + compressor.flush()


@pytest.mark.usefixtures("small_cap")
def test_a_compression_bomb_never_decodes_past_the_cap(web: FakeWeb, monkeypatch: pytest.MonkeyPatch) -> None:
    # One small chunk that inflates to 10,000 times the cap: no step may produce more than the room left plus one byte.
    outputs: list[int] = []
    real = zlib.decompressobj

    class Spy:
        def __init__(self, *args: Any) -> None:
            self._z = real(*args)

        @property
        def unconsumed_tail(self) -> bytes:
            return self._z.unconsumed_tail

        @property
        def eof(self) -> bool:
            return self._z.eof

        def decompress(self, data: bytes, max_length: int = 0) -> bytes:
            out = self._z.decompress(data, max_length)
            outputs.append(len(out))
            return out

    monkeypatch.setattr(zlib, "decompressobj", Spy)
    bomb = gzip.compress(b"a" * (CAP * 10_000))
    assert len(bomb) < CAP * 50
    web.add(PAGE, encoded(bomb, "gzip"))
    assert fetch_error() == too_large()
    assert outputs and max(outputs) <= CAP + 1
    assert sum(outputs) <= CAP + 1


@pytest.mark.usefixtures("small_cap")
@pytest.mark.parametrize(
    ("coding", "encode"), [("gzip", gzip.compress), ("deflate", zlib.compress), ("deflate", raw_deflate)]
)
def test_data_after_the_compressed_stream_is_not_read(
    web: FakeWeb, coding: str, encode: Callable[[bytes], bytes]
) -> None:
    trailing = Body(fill=b"\x00")

    def stream() -> Iterator[bytes]:
        yield encode(b"t" * 10)
        yield from trailing.stream()

    web.add(
        PAGE,
        httpx.Response(200, content=stream(), headers={"content-type": "text/plain", "content-encoding": coding}),
    )
    assert fetch_page(PAGE) == f"{RAW_PLAIN}{'t' * 10}"
    assert trailing.chunks_sent <= 1


@pytest.mark.usefixtures("small_cap")
@pytest.mark.parametrize(
    ("coding", "encode"),
    [
        ("gzip", gzip.compress),
        ("x-gzip", gzip.compress),
        ("GZIP", gzip.compress),
        ("identity, gzip", gzip.compress),
        ("deflate", zlib.compress),
        # Sent without zlib's wrapper.
        ("deflate", raw_deflate),
    ],
)
def test_a_gzip_or_deflate_body_is_decoded(web: FakeWeb, coding: str, encode: Callable[[bytes], bytes]) -> None:
    web.add(PAGE, encoded(encode(b"d" * CAP), coding))
    assert fetch_page(PAGE) == f"{RAW_PLAIN}{'d' * CAP}"


def test_an_identity_coding_is_read_as_is(web: FakeWeb) -> None:
    web.add(PAGE, encoded(b"plain", "identity"))
    assert fetch_page(PAGE) == f"{RAW_PLAIN}plain"


@pytest.mark.parametrize("coding", ["br", "zstd", "gzip, gzip", "compress"])
def test_a_coding_that_cannot_be_bounded_is_refused(web: FakeWeb, coding: str) -> None:
    web.add(PAGE, encoded(b"\x00\x01\x02", coding))
    message = fetch_error()
    assert "Unsupported content encoding" in message
    assert "only gzip, deflate are decoded" in message


@pytest.mark.parametrize("coding", ["gzip", "deflate"])
def test_a_corrupt_body_is_a_decoding_error(web: FakeWeb, coding: str) -> None:
    web.add(PAGE, encoded(b"\xff" * 64, coding))
    assert "Error decoding the response body" in fetch_error()


# --- Private-address guard ----------------------------------------------------------------------------------------


def refused(url: str, host: str, address: str) -> str:
    return f"Refused to fetch {url}: {host} resolves to {address}, which is not a public address"


def test_redirect_to_private_address_is_refused(web: FakeWeb) -> None:
    # Every hop is checked, so a public URL can't bounce the fetch to a link-local metadata address.
    metadata = "http://169.254.169.254/latest/meta-data/"
    web.add(PAGE, httpx.Response(302, headers={"location": metadata}))
    web.add(metadata, plain("instance-secret"))
    assert fetch_error() == refused(metadata, "169.254.169.254", "169.254.169.254")
    assert web.urls() == [PAGE]


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.100.100.200",
        "0.0.0.0",
        "::1",
        "fe80::1",
        "fd00:ec2::254",
        "::ffff:127.0.0.1",
        "192.0.0.8",
        "64:ff9b:1::1",
        "2002:7f00:1::",
        "2001:2::1",
        "224.0.0.251",
        "3fff::1",
    ],
)
def test_private_address_is_refused_before_any_request(web: FakeWeb, address: str) -> None:
    host = f"[{address}]" if ":" in address else address
    message = fetch_error(f"http://{host}/admin")
    # httpx normalizes the host (::ffff:127.0.0.1 becomes ::ffff:7f00:1), so only the shape is pinned.
    assert message.startswith("Refused to fetch http://")
    assert "which is not a public address" in message
    assert web.requests == []


@pytest.mark.parametrize("address", ["10.1.2.3", "192.168.1.8", "::1", "fd00::1"])
def test_hostname_resolving_to_a_private_address_is_refused(web: FakeWeb, address: str) -> None:
    # Fails closed when any one of a name's addresses is private.
    web.dns["intranet.example.com"] = [PUBLIC_IP, address]
    url = "https://intranet.example.com/"
    assert fetch_error(url) == refused(url, "intranet.example.com", address)
    assert web.requests == []


@pytest.mark.parametrize(
    "address", ["192.0.0.9", "192.0.0.10", "2001:1::1", "2001:3::1", "2001:20::1", "64:ff9b::808:808", "::ffff:0:808:808"]
)
def test_public_addresses_in_special_ranges_are_allowed(web: FakeWeb, address: str) -> None:
    web.dns["anycast.example.com"] = [address]
    url = "https://anycast.example.com/"
    web.add(url, plain("ok"))
    assert fetch_page(url) == f"{RAW_PLAIN}ok"
    assert web.urls() == [url]


def test_unresolvable_host_is_left_to_the_transport(web: FakeWeb) -> None:
    url = "https://unknown.example/"
    web.dns["unknown.example"] = []
    web.add(url, plain("ok"))
    assert fetch_page(url) == f"{RAW_PLAIN}ok"
    assert web.lookups == ["unknown.example"]


@pytest.mark.parametrize(
    ("url", "connected_host"),
    [
        # IDNA 2003 (getaddrinfo's codec) maps ß and final sigma differently from IDNA 2008 (httpx's).
        ("http://faß.example.com/", "xn--fa-hia.example.com"),
        ("http://xn--fa-hia.example.com/", "xn--fa-hia.example.com"),
        ("http://σοφος.example.com/", "xn--0xaajbq.example.com"),
    ],
)
def test_guard_resolves_the_name_the_connection_uses(web: FakeWeb, url: str, connected_host: str) -> None:
    web.dns["fass.example.com"] = [PUBLIC_IP]
    web.dns["σοφοσ.example.com"] = [PUBLIC_IP]
    web.dns[connected_host] = ["127.0.0.1"]
    web.add(f"http://{connected_host}/", plain("internal-secret"))
    assert f": {connected_host} resolves to 127.0.0.1, which is not a public" in fetch_error(url)
    assert web.lookups == [connected_host]
    assert web.requests == []


def test_guard_uses_the_real_resolver() -> None:
    # No web fixture: the real getaddrinfo resolves localhost to loopback, refused before any connection.
    url = "http://localhost:9/"
    assert fetch_error(url).startswith(f"Refused to fetch {url}: localhost resolves to ")


# --- The Readability.js runner ------------------------------------------------------------------------------------


@pytest.fixture
def fresh_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch, "_probed", False)
    monkeypatch.setattr(fetch, "_node", None)


@pytest.mark.usefixtures("fresh_probe")
def test_no_node_on_path(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(fetch.shutil, "which", lambda _: None)
    assert fetch.extract_article(ARTICLE_HTML) is None
    assert "Node.js was not found on PATH" in caplog.text


@pytest.mark.usefixtures("fresh_probe")
def test_probe_runs_once_per_process(monkeypatch: pytest.MonkeyPatch) -> None:
    probes: list[bool] = []
    monkeypatch.setattr(fetch, "_find_node", lambda: probes.append(True) or "node")
    assert fetch.node_path() == "node"
    assert fetch.node_path() == "node"
    assert probes == [True]


def test_kill_tree_uses_taskkill_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    runs: list[list[str]] = []
    killed: list[bool] = []

    class Proc:
        pid = 4242

        def kill(self) -> None:
            killed.append(True)

    monkeypatch.setattr(fetch.sys, "platform", "win32")
    monkeypatch.setattr(fetch.subprocess, "run", lambda argv, **_: runs.append(argv))
    fetch._kill_tree(cast("subprocess.Popen[str]", Proc()))
    assert runs == [["taskkill", "/F", "/T", "/PID", "4242"]]
    assert killed == [True]


def test_kill_tree_kills_the_child_when_taskkill_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    killed: list[bool] = []
    timeouts: list[Any] = []

    class Proc:
        pid = 4242

        def kill(self) -> None:
            killed.append(True)

    def run(argv: list[str], **kwargs: Any) -> None:
        timeouts.append(kwargs.get("timeout"))
        raise OSError("taskkill is blocked")

    monkeypatch.setattr(fetch.sys, "platform", "win32")
    monkeypatch.setattr(fetch.subprocess, "run", run)
    fetch._kill_tree(cast("subprocess.Popen[str]", Proc()))
    assert timeouts == [fetch.KILL_TIMEOUT_SECONDS]
    assert killed == [True]


def test_hanging_extraction_is_killed_and_falls_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    # Python stands in for node, and runs an "ExtractArticle.js" that sleeps forever.
    (tmp_path / "ExtractArticle.js").write_text("import time\ntime.sleep(3600)\n")
    monkeypatch.setattr(fetch, "node_path", lambda: sys.executable)
    monkeypatch.setattr(fetch, "_javascript_dir", lambda: tmp_path)
    monkeypatch.setattr(fetch, "EXTRACT_TIMEOUT_SECONDS", 1.0)
    text = fetch._html_to_markdown(ARTICLE_HTML)
    assert "did not finish within 1 s and was killed" in caplog.text
    assert "This is a link in a test paragraph" in text
    assert "https://example.com/x" not in text
