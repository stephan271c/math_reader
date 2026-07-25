from __future__ import annotations

from dataclasses import dataclass

import pytest

from doc_processing.text_spans import (
    SpanOverlapIndex,
    TextSpan,
    clamp_span,
    half_open_span_line_numbers,
    line_start_offsets,
    spans_overlap,
    trim_text_span,
)


@dataclass(frozen=True, slots=True)
class OtherSpan:
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class TaggedSpan:
    start: int
    end: int
    tag: str
    page_indices: tuple[int, ...]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", (0,)),
        ("single line", (0,)),
        ("a\nbc\n", (0, 2, 5)),
    ],
)
def test_line_start_offsets_are_immutable_and_include_trailing_empty_line(
    text: str,
    expected: tuple[int, ...],
) -> None:
    assert line_start_offsets(text) == expected


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (0, 0, (1, 1)),
        (1, 1, (1, 1)),
        (2, 2, (1, 1)),
        (3, 3, (2, 2)),
        (5, 5, (2, 2)),
        (1, 5, (1, 2)),
        (0, 2, (1, 1)),
        (0, 3, (1, 1)),
        (-4, -4, (1, 1)),
        (99, 99, (2, 2)),
    ],
)
def test_half_open_span_line_numbers_preserve_boundary_and_defensive_behavior(
    start: int,
    end: int,
    expected: tuple[int, int],
) -> None:
    assert (
        half_open_span_line_numbers(
            line_start_offsets("ab\ncd"),
            start=start,
            end=end,
        )
        == expected
    )


def test_half_open_span_line_numbers_map_text_end_after_trailing_newline() -> None:
    text = "a\n"

    assert half_open_span_line_numbers(
        line_start_offsets(text),
        start=len(text),
        end=len(text),
    ) == (2, 2)


def test_text_span_try_from_offsets_accepts_valid_half_open_range() -> None:
    assert TextSpan.try_from_offsets(2, 5, text_length=8) == TextSpan(2, 5)


@pytest.mark.parametrize(
    ("start", "end", "text_length"),
    [
        (True, 5, 8),
        (0, False, 8),
        ("0", 5, 8),
        (0, "5", 8),
        (-1, 5, 8),
        (5, 5, 8),
        (6, 5, 8),
        (0, 9, 8),
    ],
)
def test_text_span_try_from_offsets_rejects_invalid_offsets(
    start: object, end: object, text_length: int
) -> None:
    assert TextSpan.try_from_offsets(start, end, text_length=text_length) is None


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


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        pytest.param(TextSpan(0, 4), TextSpan(3, 6), True, id="text-span-overlap"),
        pytest.param(
            TextSpan(0, 4),
            TextSpan(4, 6),
            False,
            id="text-span-touching-edge",
        ),
        pytest.param(
            OtherSpan(0, 4),
            TextSpan(3, 6),
            True,
            id="structural-span-overlap",
        ),
        pytest.param(
            OtherSpan(0, 4),
            TextSpan(4, 6),
            False,
            id="structural-span-touching-edge",
        ),
    ],
)
def test_spans_overlap_uses_half_open_ranges_and_structural_bounds(
    left: TextSpan | OtherSpan,
    right: TextSpan,
    expected: bool,
) -> None:
    assert spans_overlap(left, right) is expected


def test_span_overlap_index_matches_sorted_reference_scan() -> None:
    spans = [
        TaggedSpan(10, 20, "right", (1,)),
        TaggedSpan(2, 14, "cross-page", (0, 1)),
        TaggedSpan(4, 8, "nested", (0,)),
        TaggedSpan(2, 14, "duplicate", (1,)),
        TaggedSpan(0, 2, "touching-left", (0,)),
        TaggedSpan(20, 24, "touching-right", (1,)),
    ]
    index = SpanOverlapIndex.build(spans)
    ordered = sorted(spans, key=lambda span: (span.start, span.end))

    for start, end in [(0, 2), (2, 4), (4, 8), (8, 10), (10, 20), (14, 20)]:
        expected = tuple(
            span for span in ordered if span.start < end and span.end > start
        )
        assert index.overlapping(start, end) == expected


@pytest.mark.parametrize(
    ("start", "end"),
    [(-1, 2), (2, 2), (3, 2), (True, 2), (0, False), ("0", 2)],
)
def test_span_overlap_index_rejects_invalid_queries(start: object, end: object) -> None:
    index = SpanOverlapIndex.build([OtherSpan(0, 4)])

    assert index.overlapping(start, end) == ()
