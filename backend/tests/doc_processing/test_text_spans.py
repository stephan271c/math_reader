from __future__ import annotations

from dataclasses import dataclass

from doc_processing.text_spans import (
    TextSpan,
    clamp_span,
    spans_overlap,
    trim_text_span,
)


@dataclass(frozen=True, slots=True)
class OtherSpan:
    start: int
    end: int


def test_clamp_span_keeps_order_inside_text_bounds() -> None:
    assert clamp_span(-5, 20, 10) == TextSpan(0, 10)
    assert clamp_span(8, 2, 10) == TextSpan(8, 8)


def test_trim_text_span_returns_adjusted_span_and_text() -> None:
    assert trim_text_span("  alpha beta  ", 0, 14) == (
        TextSpan(2, 12),
        "alpha beta",
    )


def test_trim_text_span_returns_none_for_empty_content() -> None:
    assert trim_text_span("  \n\t  ", 0, 6) is None


def test_spans_overlap_uses_half_open_ranges() -> None:
    assert spans_overlap(TextSpan(0, 4), TextSpan(3, 6))
    assert not spans_overlap(TextSpan(0, 4), TextSpan(4, 6))


def test_spans_overlap_accepts_structural_span_bounds() -> None:
    assert spans_overlap(OtherSpan(0, 4), TextSpan(3, 6))
    assert not spans_overlap(OtherSpan(0, 4), TextSpan(4, 6))
