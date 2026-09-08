"""Strict full-text span lookup that preserves markdown character offsets."""

from __future__ import annotations

from array import array
from bisect import bisect_left
from dataclasses import dataclass
import re


@dataclass(frozen=True, slots=True)
class StrictFullTextSpanMatch:
    """A half-open markdown span plus the strict strategy that found it."""

    span: tuple[int, int]
    strategy: str


def _is_token_char(char: str) -> bool:
    return char.isalnum() or char == "_"


def _has_token_boundaries(text: str, *, start: int, end: int) -> bool:
    return (start <= 0 or not _is_token_char(text[start - 1])) and (
        end >= len(text) or not _is_token_char(text[end])
    )


def _direct_match(
    markdown_text: str,
    text: str,
    *,
    start_at: int,
    end_at: int,
    case_sensitive: bool,
    prepared_search: PreparedStrictTextSearch | None = None,
) -> tuple[int, int] | None:
    if not case_sensitive:
        search = prepared_search or PreparedStrictTextSearch(markdown_text)
        return search._case_insensitive_direct(text, start_at=start_at, end_at=end_at)
    needle = text
    haystack = markdown_text
    search_at = start_at
    while search_at <= end_at:
        found = haystack.find(needle, search_at, end_at)
        if found < 0:
            return None
        span = (found, found + len(text))
        if _has_token_boundaries(
            markdown_text,
            start=span[0],
            end=span[1],
        ):
            return span
        search_at = found + 1
    return None


class PreparedStrictTextSearch:
    """Lazily prepare one case-search representation for a streamed document build.

    Lowercasing can expand Unicode characters. Only actual raw boundaries can
    delimit matches; a position inside an expansion is never a raw text offset.
    """

    def __init__(self, markdown_text: str) -> None:
        self.markdown_text = markdown_text
        self._lowered: str | None = None
        self._raw_boundaries: array[int] | None = None

    def _case_insensitive_direct(
        self, text: str, *, start_at: int, end_at: int
    ) -> tuple[int, int] | None:
        if self._lowered is None:
            self._lowered = self.markdown_text.lower()
            if len(self._lowered) != len(self.markdown_text):
                boundaries = array("Q", [0])
                for char in self.markdown_text:
                    boundaries.append(boundaries[-1] + len(char.lower()))
                self._raw_boundaries = boundaries
        boundaries = self._raw_boundaries
        start = boundaries[start_at] if boundaries is not None else start_at
        end = boundaries[end_at] if boundaries is not None else end_at
        needle = text.lower()
        while start <= end:
            found = self._lowered.find(needle, start, end)
            if found < 0:
                return None
            found_end = found + len(needle)
            if boundaries is None:
                raw_start, raw_end = found, found_end
            else:
                raw_start = bisect_left(boundaries, found)
                raw_end = bisect_left(boundaries, found_end)
                if boundaries[raw_start] != found or boundaries[raw_end] != found_end:
                    start = found + 1
                    continue
            if _has_token_boundaries(self.markdown_text, start=raw_start, end=raw_end):
                return raw_start, raw_end
            start = found + 1
        return None

    def find_span(
        self, text: str, *, start_at: int = 0, end_at: int | None = None
    ) -> tuple[int, int] | None:
        match = find_strict_full_text_span_match(
            self.markdown_text,
            text,
            start_at=start_at,
            end_at=end_at,
            prepared_search=self,
        )
        return match.span if match is not None else None


def find_strict_full_text_span_match(
    markdown_text: str,
    text: str,
    *,
    start_at: int = 0,
    end_at: int | None = None,
    prepared_search: PreparedStrictTextSearch | None = None,
) -> StrictFullTextSpanMatch | None:
    """Find a whole-token, half-open span for text within a clamped search window."""

    if not text.strip():
        return None

    clamped_start = max(0, min(start_at, len(markdown_text)))
    clamped_end = (
        len(markdown_text)
        if end_at is None
        else max(0, min(end_at, len(markdown_text)))
    )
    if clamped_start >= clamped_end:
        return None

    direct = _direct_match(
        markdown_text,
        text,
        start_at=clamped_start,
        end_at=clamped_end,
        case_sensitive=True,
    )
    if direct is not None:
        return StrictFullTextSpanMatch(span=direct, strategy="direct")

    case_insensitive_direct = _direct_match(
        markdown_text,
        text,
        start_at=clamped_start,
        end_at=clamped_end,
        case_sensitive=False,
        prepared_search=prepared_search,
    )
    if case_insensitive_direct is not None:
        return StrictFullTextSpanMatch(
            span=case_insensitive_direct,
            strategy="case_insensitive_direct",
        )

    tokens = [re.escape(token) for token in text.split() if token]
    if not tokens:
        return None

    # Whitespace-compacted matching tolerates line wrapping but still requires
    # whole-token boundaries, so it cannot match inside a longer markdown token.
    pattern = r"\s+".join(tokens)
    # Patterns contain escaped literal tokens and whitespace, with no anchors.
    # pos/endpos therefore retain the sliced-window semantics and raw offsets.
    compiled = re.compile(pattern, flags=re.IGNORECASE)
    for match in compiled.finditer(markdown_text, clamped_start, clamped_end):
        start = match.start()
        end = match.end()
        if _has_token_boundaries(
            markdown_text,
            start=start,
            end=end,
        ):
            return StrictFullTextSpanMatch(
                span=(start, end),
                strategy="compact_whitespace",
            )
    return None


def find_strict_full_text_span(
    markdown_text: str,
    text: str,
    *,
    start_at: int = 0,
    end_at: int | None = None,
) -> tuple[int, int] | None:
    match = find_strict_full_text_span_match(
        markdown_text,
        text,
        start_at=start_at,
        end_at=end_at,
    )
    return match.span if match is not None else None
