"""Deterministic final geometry partitioning for reconciled fragments."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from doc_processing.extraction.statement_location import (
    CanonicalStatementLocation,
    SpanLocationEvidence,
)
from doc_processing.text_spans import TextSpan


@dataclass(frozen=True, slots=True)
class ResidualGeometryResult:
    """Safe retained geometry and bounded evidence about removed overlap."""

    locations: dict[int, CanonicalStatementLocation | SpanLocationEvidence]
    partition_count: int
    abstained_count: int


def spans_intersect(left: TextSpan, right: TextSpan) -> bool:
    return left.start < right.end and right.start < left.end


def span_contains(outer: TextSpan, inner: TextSpan) -> bool:
    return outer.start <= inner.start and inner.end <= outer.end


def partition_overlapping_locations(
    markdown_text: str,
    locations: Mapping[int, CanonicalStatementLocation | SpanLocationEvidence],
) -> ResidualGeometryResult:
    """Keep source-ordered locations and abstain from disputed ownership."""

    del markdown_text

    ordered = sorted(
        ((index, _location_span(location)) for index, location in locations.items()),
        key=lambda item: item[0],
    )
    abstained: set[int] = set()
    for position, (left_index, left_span) in enumerate(ordered):
        for right_index, right_span in ordered[position + 1 :]:
            if left_span.end > right_span.start:
                abstained.add(left_index)
                abstained.add(right_index)

    result: dict[int, CanonicalStatementLocation | SpanLocationEvidence] = {}
    for index, _span in ordered:
        if index not in abstained:
            result[index] = locations[index]

    return ResidualGeometryResult(
        locations=result,
        partition_count=0,
        abstained_count=len(abstained),
    )


def _location_span(
    location: CanonicalStatementLocation | SpanLocationEvidence,
) -> TextSpan:
    if isinstance(location, CanonicalStatementLocation):
        return location.span
    if location.document_span is None:
        raise ValueError("reconciliation statement location must carry a span")
    return TextSpan(*location.document_span)


__all__ = [
    "ResidualGeometryResult",
    "partition_overlapping_locations",
    "span_contains",
    "spans_intersect",
]
