"""Shared text span primitives for OCR-derived markdown.

Offsets are zero-based character positions into the exact source text being
validated. Spans use half-open intervals: ``start`` is included and ``end`` is
excluded.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import Generic, Protocol, TypeVar


class SupportsSpanBounds(Protocol):
    """Minimal span contract for overlap checks across local span-like types."""

    @property
    def start(self) -> int: ...

    @property
    def end(self) -> int: ...


_SpanT = TypeVar("_SpanT", bound=SupportsSpanBounds)


@dataclass(frozen=True, slots=True)
class SpanOverlapIndex(Generic[_SpanT]):
    """Immutable half-open overlap index for possibly nested ordered spans."""

    spans: tuple[_SpanT, ...]
    starts: tuple[int, ...]
    prefix_max_ends: tuple[int, ...]

    @classmethod
    def build(
        cls, spans: list[_SpanT] | tuple[_SpanT, ...]
    ) -> SpanOverlapIndex[_SpanT]:
        ordered = tuple(sorted(spans, key=lambda span: (span.start, span.end)))
        starts: list[int] = []
        prefix_max_ends: list[int] = []
        maximum_end = -1
        for span in ordered:
            starts.append(span.start)
            maximum_end = max(maximum_end, span.end)
            prefix_max_ends.append(maximum_end)
        return cls(
            spans=ordered,
            starts=tuple(starts),
            prefix_max_ends=tuple(prefix_max_ends),
        )

    def overlapping(self, start: object, end: object) -> tuple[_SpanT, ...]:
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
            or start < 0
            or start >= end
        ):
            return ()
        first_candidate = bisect_right(self.prefix_max_ends, start)
        candidate_end = bisect_left(self.starts, end, lo=first_candidate)
        return tuple(
            span
            for span in self.spans[first_candidate:candidate_end]
            if span.end > start
        )


@dataclass(frozen=True, slots=True)
class TextSpan:
    """Half-open character span within a single text buffer.

    Boundary helpers decide whether empty spans are allowed; untrusted offsets
    should enter through ``try_from_offsets``.
    """

    start: int
    end: int

    @classmethod
    def try_from_offsets(
        cls,
        start: object,
        end: object,
        *,
        text_length: int,
    ) -> TextSpan | None:
        """Validate external offsets without coercing malformed boundary data."""
        # ``bool`` is an ``int`` subclass, but serialized offset payloads must
        # carry numeric positions rather than truth values.
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
        ):
            return None
        if not (0 <= start < end <= text_length):
            return None
        return cls(start, end)


@dataclass(frozen=True, slots=True)
class TextSlice:
    """Text paired with the source span it was sliced from."""

    span: TextSpan
    text: str

    @property
    def start(self) -> int:
        return self.span.start

    @property
    def end(self) -> int:
        return self.span.end


def line_start_offsets(text: str) -> tuple[int, ...]:
    """Return immutable zero-based offsets for every line start in text."""

    return (0, *(match.end() for match in re.finditer(r"\n", text)))


def half_open_span_line_numbers(
    line_starts: Sequence[int],
    *,
    start: int,
    end: int,
) -> tuple[int, int]:
    """Map a half-open character span to inclusive one-based line numbers."""

    start_line = bisect_right(line_starts, max(0, start)) or 1
    end_line = bisect_right(line_starts, max(0, start, end - 1)) or 1
    return start_line, end_line


def clamp_span(start: int, end: int, text_len: int) -> TextSpan:
    """Fit a candidate span inside text bounds, allowing an empty result."""
    clamped_start = max(0, min(start, text_len))
    clamped_end = max(clamped_start, min(end, text_len))
    return TextSpan(clamped_start, clamped_end)


def trim_text_span(text: str, start: int, end: int) -> tuple[TextSpan, str] | None:
    """Trim surrounding whitespace while keeping offsets in the original text."""
    span = clamp_span(start, end, len(text))
    start = span.start
    end = span.end
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    trimmed = TextSpan(start, end)
    return trimmed, text[start:end]


def spans_overlap(left: SupportsSpanBounds, right: SupportsSpanBounds) -> bool:
    return left.start < right.end and left.end > right.start
