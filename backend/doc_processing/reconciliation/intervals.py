"""Deterministic final geometry partitioning for reconciled fragments."""

from __future__ import annotations

from collections.abc import Mapping

from doc_processing.extraction.statement_location import CanonicalStatementLocation
from doc_processing.text_spans import TextSpan


def spans_intersect(left: TextSpan, right: TextSpan) -> bool:
    return left.start < right.end and right.start < left.end


def span_contains(outer: TextSpan, inner: TextSpan) -> bool:
    return outer.start <= inner.start and inner.end <= outer.end


def partition_overlapping_locations(
    markdown_text: str,
    locations: Mapping[int, CanonicalStatementLocation],
) -> tuple[dict[int, CanonicalStatementLocation], int]:
    """Split residual overlap at floor midpoints in final document order.

    For an odd-sized intersection the floor midpoint gives the extra character
    to the right statement. The operation changes geometry only; identities and
    already selected statement bodies are untouched.
    """

    ordered = sorted(
        ((index, location.span) for index, location in locations.items()),
        key=lambda item: (item[1].start, item[1].end, item[0]),
    )
    mutable = [[index, span.start, span.end] for index, span in ordered]
    partition_count = 0
    component_start = 0
    while component_start < len(mutable):
        component_end = component_start + 1
        union_end = mutable[component_start][2]
        while component_end < len(mutable) and mutable[component_end][1] < union_end:
            union_end = max(union_end, mutable[component_end][2])
            component_end += 1
        component = mutable[component_start:component_end]
        if len(component) > 1:
            union_start = component[0][1]
            preferred = [
                (right[1] + left[2]) // 2
                for left, right in zip(component, component[1:], strict=False)
            ]
            valid_preferred = all(
                component[index][1] < boundary < component[index + 1][2]
                for index, boundary in enumerate(preferred)
            ) and all(
                left < right
                for left, right in zip(preferred, preferred[1:], strict=False)
            )
            if valid_preferred:
                boundaries = preferred
            else:
                width = union_end - union_start
                if width < len(component):
                    raise ValueError(
                        "residual overlap component cannot be partitioned into nonempty spans"
                    )
                boundaries = [
                    union_start + (width * ordinal) // len(component)
                    for ordinal in range(1, len(component))
                ]
            edges = [union_start, *boundaries, union_end]
            for index, row in enumerate(component):
                row[1], row[2] = edges[index], edges[index + 1]
            partition_count += len(component) - 1
        component_start = component_end

    result = {}
    for index, start, end in mutable:
        original = locations[int(index)]
        span = TextSpan(int(start), int(end))
        result[int(index)] = (
            original
            if span == original.span
            else CanonicalStatementLocation.from_exact_document_span(
                markdown_text,
                span,
                anomalies=("residual_overlap_partitioned",),
            )
        )
    return result, partition_count


__all__ = [
    "partition_overlapping_locations",
    "span_contains",
    "spans_intersect",
]
