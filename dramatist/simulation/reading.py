"""A private, immutable text document and the passages that One can actually see."""

import re
from bisect import bisect_right
from urllib.parse import unquote, urldefrag

from pydantic import Field, model_validator

from .episodic import Record

PASSAGE_TOKENS = 448
OVERLAP_TOKENS = 24


class Link(Record):
    label: str
    url: str


class Failure(Record):
    url: str
    error: str


def passage_ranges(text, tokenizer):
    """Prefer paragraph breaks, then sentences, then words. Slice Unicode, never token bytes."""
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    starts = [a for a, _ in offsets]
    first = 0
    while first + PASSAGE_TOKENS < len(starts):
        limit = first + PASSAGE_TOKENS
        lo, hi = starts[first + 320], starts[limit]
        end = text.rfind("\n", lo, hi)
        if end < 0:
            end = max(text.rfind(p, lo, hi) for p in (". ", "! ", "? ", "。", "！", "？"))
        if end < 0:
            end = text.rfind(" ", lo, hi)
        end = hi if end < 0 else end + 1
        yield starts[first], end
        first = bisect_right(starts, end - 1) - OVERLAP_TOKENS
        # Avoid starting the overlap halfway through a word when possible.
        for i in range(first, first + OVERLAP_TOKENS // 2):
            if text[starts[i] - 1].isspace():
                first = i
                break
    if offsets:
        yield starts[first], len(text)


class Document(Record):
    """Stored once at fetch time. Neither the model nor the memory encoder gets this object."""

    text: str
    ranges: tuple[tuple[int, int], ...]
    links: tuple[tuple[int, Link], ...]
    headings: tuple[Link, ...]
    anchors: dict[str, int]

    def section(self, url):
        return self.anchors.get(unquote(urldefrag(url).fragment))

    def locate(self, offset):
        return bisect_right(self.ranges, offset, key=lambda span: span[0]) - 1

    def view(self, url, index, source=None, *, offset=None, match_end=None):
        start, end = self.ranges[index]
        if offset is not None:
            start = offset
        if match_end is not None:
            end = match_end
        menu = {}
        for position, link in self.links:
            if position >= end:
                break
            if position >= start:
                menu.setdefault(link.url, link)
                if len(menu) == 30:
                    break
        sections = {}
        for heading in self.headings:
            target = self.section(heading.url)
            if target is not None and not start <= target < end and heading.url not in menu:
                sections.setdefault(heading.url, heading)
                if len(sections) == 30:
                    break
        # Reserve space for both kinds when the combined list would overflow.
        links = list(menu.values())[: max(20, 30 - len(sections))]
        links.extend(list(sections.values())[: 30 - len(links)])
        return Page(
            url=url,
            text=self.text[start:end].strip(),
            links=tuple(links),
            passage=index + 1,
            passages=len(self.ranges),
            document=self if source is None else None,
            source=source,
        )

    def open(self, url, source=None):
        offset = self.section(url) or 0
        return self.view(url, self.locate(offset), source, offset=offset)

    def find(self, page, text, source):
        # One result per passage, moving forward and wrapping once.
        pattern = r"\s+".join(map(re.escape, text.split()))
        regex = re.compile(pattern, re.IGNORECASE)
        start = self.ranges[page.passage][0] if page.passage < len(self.ranges) else 0
        match = regex.search(self.text, start) or regex.search(self.text)
        if not match:
            return Failure(url=page.url, error="Text not found on this page")
        index = self.locate(match.start())
        # Include context for a phrase that straddles two overlapping passages.
        if match.end() > self.ranges[index][1]:
            return self.view(
                page.url,
                index,
                source,
                offset=max(self.ranges[index][0], match.start() - 64),
                match_end=min(len(self.text), match.end() + 64),
            )
        return self.view(page.url, index, source)


class Page(Record):
    url: str
    text: str
    links: tuple[Link, ...] = ()
    passage: int | None = Field(default=None, ge=1, exclude_if=lambda v: v is None)
    passages: int | None = Field(default=None, ge=1, exclude_if=lambda v: v is None)
    # Later movements and cached returns point directly at the original fetch event.
    document: Document | None = Field(default=None, exclude_if=lambda v: v is None)
    source: int | None = Field(default=None, ge=0, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def check_cursor(self):
        if self.document is None and self.source is None:
            if self.passage is not None or self.passages is not None:
                raise ValueError("Missing document for indexed passage")
        elif not self.passage or not self.passages or self.passage > self.passages:
            raise ValueError("Invalid reading position")
        elif self.document is not None and (
            self.source is not None or self.passages != len(self.document.ranges)
        ):
            raise ValueError("Inconsistent document index")
        return self

    def visible(self, *, links=False):
        hidden = {"document", "source"}
        if not links:
            hidden.add("links")
        return self.model_dump(mode="json", exclude=hidden)


def outcome(result):
    if isinstance(result, Page):
        return result.visible(links=True)
    return result.model_dump(mode="json") if result else None
