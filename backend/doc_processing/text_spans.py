from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class SupportsSpanBounds(Protocol):
    @property
    def start(self) -> int: ...

    @property
    def end(self) -> int: ...


@dataclass(frozen=True, slots=True)
class TextSpan:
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
    span: TextSpan
    text: str

    @property
    def start(self) -> int:
        return self.span.start

    @property
    def end(self) -> int:
        return self.span.end


def clamp_span(start: int, end: int, text_len: int) -> TextSpan:
    clamped_start = max(0, min(start, text_len))
    clamped_end = max(clamped_start, min(end, text_len))
    return TextSpan(clamped_start, clamped_end)


def trim_text_span(text: str, start: int, end: int) -> tuple[TextSpan, str] | None:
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
