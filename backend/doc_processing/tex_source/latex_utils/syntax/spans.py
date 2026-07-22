"""Half-open source-span utilities for LaTeX scanners.

All spans are zero-based ``(start, end)`` character offsets into the original
source, with ``end`` excluded. Masking keeps newlines intact so later line
number calculations still refer to the same TeX lines.
"""

from __future__ import annotations

from typing import Iterable


def merge_spans(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted((start, end) for start, end in spans if start < end)
    if not ordered:
        return []
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def span_overlaps(spans: Iterable[tuple[int, int]], start: int, end: int) -> bool:
    return any(start < span_end and span_start < end for span_start, span_end in spans)


def is_position_in_spans(spans: Iterable[tuple[int, int]], pos: int) -> bool:
    return any(start <= pos < end for start, end in spans)


def mask_spans(text: str, spans: Iterable[tuple[int, int]]) -> str:
    """Blank covered characters while preserving offsets and line breaks."""
    chars = list(text)
    for raw_start, raw_end in spans:
        start = max(raw_start, 0)
        end = min(raw_end, len(chars))
        for idx in range(start, end):
            if chars[idx] != "\n":
                chars[idx] = " "
    return "".join(chars)


def only_whitespace_or_comments(text: str) -> bool:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("%"):
            continue
        return False
    return True


__all__ = [
    "is_position_in_spans",
    "mask_spans",
    "merge_spans",
    "only_whitespace_or_comments",
    "span_overlaps",
]
