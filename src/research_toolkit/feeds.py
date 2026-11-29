"""Read RSS and Atom feeds into one fixed shape. (Plumbing.)

Fetching and normalising feeds only. Which items the agent sees, how much of
their text, and whether this sits behind a tool is left to the caller.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser

import feedparser
import httpx

USER_AGENT = "research-toolkit/0.1 (personal feed reader)"


@dataclass(frozen=True)
class FeedItem:
    source: str                 # the feed's own title
    id: str                     # <guid> / <id>; falls back to the link
    title: str
    url: str
    published: datetime | None  # UTC
    author: str | None
    text: str                   # body as plain text
    html: str                   # body as the feed sent it (sanitised by feedparser)


@dataclass(frozen=True)
class FeedResult:
    url: str
    status: int                 # 200, or 304 when nothing changed since etag/modified
    etag: str | None            # pass back next time for a conditional GET
    modified: str | None
    items: list[FeedItem] = field(default_factory=list)  # newest first


class _TextExtractor(HTMLParser):
    BLOCK = {"p", "br", "div", "li", "tr", "blockquote", "pre", "h1", "h2", "h3", "h4", "h5", "h6"}
    SKIP = {"script", "style"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skipping += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skipping = max(0, self._skipping - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skipping:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    """Strip tags, keep one line per block element."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return "\n".join(line for line in lines if line)


def _body(entry) -> str:
    # RSS <content:encoded> and Atom <content> land in entry.content; <description>/<summary> in entry.summary.
    candidates = [c.get("value", "") for c in entry.get("content", [])] + [entry.get("summary", "")]
    return max(candidates, key=len)


def _published(entry) -> datetime | None:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")  # struct_time in UTC
    return datetime.fromtimestamp(calendar.timegm(tuple=parsed), timezone.utc) if parsed else None


def read_feed(url: str, *, etag: str | None = None, modified: str | None = None,
              timeout: float = 20.0) -> FeedResult:
    """Fetch one feed. Raises httpx errors on network/HTTP failure, ValueError if the URL isn't a feed."""
    headers = {"User-Agent": USER_AGENT}
    if etag:
        headers["If-None-Match"] = etag
    if modified:
        headers["If-Modified-Since"] = modified

    response = httpx.get(url=url, headers=headers, timeout=timeout, follow_redirects=True)
    if response.status_code == 304:
        return FeedResult(url=url, status=304, etag=etag, modified=modified)
    response.raise_for_status()

    parsed = feedparser.parse(url_file_stream_or_string=response.content)
    if parsed.bozo and not parsed.entries:
        raise ValueError(f"{url} is not a readable feed: {parsed.bozo_exception}")

    source = parsed.feed.get("title", url)
    items = []
    for entry in parsed.entries:
        html = _body(entry=entry)
        link = entry.get("link", "")
        items.append(FeedItem(
            source=source,
            id=entry.get("id") or link,
            title=entry.get("title", "").strip(),
            url=link,
            published=_published(entry=entry),
            author=entry.get("author"),
            text=html_to_text(html=html),
            html=html,
        ))
    items.sort(key=lambda i: i.published or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    return FeedResult(url=url, status=response.status_code, etag=response.headers.get("etag"),
                      modified=response.headers.get("last-modified"), items=items)
