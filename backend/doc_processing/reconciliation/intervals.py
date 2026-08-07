"""Deterministic final geometry partitioning for reconciled fragments."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

from doc_processing.extraction.statement_location import CanonicalStatementLocation
from doc_processing.text_spans import TextSpan


@dataclass(frozen=True, slots=True)
class ResidualGeometryResult:
    """Safe retained geometry and bounded evidence about removed overlap."""

    locations: dict[int, CanonicalStatementLocation]
    partition_count: int
    abstained_count: int


def spans_intersect(left: TextSpan, right: TextSpan) -> bool:
    return left.start < right.end and right.start < left.end


def span_contains(outer: TextSpan, inner: TextSpan) -> bool:
    return outer.start <= inner.start and inner.end <= outer.end


def _multiway_participants(rows: list[tuple[int, TextSpan]]) -> set[int]:
    starts: defaultdict[int, set[int]] = defaultdict(set)
    ends: defaultdict[int, set[int]] = defaultdict(set)
    for index, span in rows:
        starts[span.start].add(index)
        ends[span.end].add(index)

    participants: set[int] = set()
    active: set[int] = set()
    points = sorted(set(starts) | set(ends))
    for point, following in zip(points, points[1:], strict=False):
        active.difference_update(ends[point])
        active.update(starts[point])
        if point < following and len(active) >= 3:
            participants.update(active)
    return participants


def _overlap_runs(rows: list[tuple[int, TextSpan]]) -> list[list[tuple[int, TextSpan]]]:
    runs: list[list[tuple[int, TextSpan]]] = []
    start = 0
    while start < len(rows):
        end = start + 1
        while end < len(rows) and rows[end - 1][1].end > rows[end][1].start:
            end += 1
        if end - start > 1:
            runs.append(rows[start:end])
        start = end
    return runs


def _partition_run(
    run: list[tuple[int, TextSpan]],
) -> dict[int, TextSpan] | None:
    boundaries = [
        (max(left.start, right.start) + min(left.end, right.end)) // 2
        for (_, left), (_, right) in zip(run, run[1:], strict=False)
    ]
    candidates: dict[int, TextSpan] = {}
    for position, (index, original) in enumerate(run):
        start = original.start if position == 0 else boundaries[position - 1]
        end = original.end if position == len(run) - 1 else boundaries[position]
        if not (original.start <= start < end <= original.end):
            return None
        candidates[index] = TextSpan(start, end)
    return candidates


def partition_overlapping_locations(
    markdown_text: str,
    locations: Mapping[int, CanonicalStatementLocation],
) -> ResidualGeometryResult:
    """Partition pairwise overlap without inventing multi-way ownership.

    Final statement indices define order. Floor midpoint division gives the odd
    extra character in a shared interval to the right statement. Rows involved
    in true depth-three overlap, or in an infeasible ordered partition, retain
    their statement identity but abstain from geometry.
    """

    ordered = sorted(
        ((index, location.span) for index, location in locations.items()),
        key=lambda item: item[0],
    )
    abstained = _multiway_participants(ordered)
    retained_rows = [row for row in ordered if row[0] not in abstained]
    spans = {index: span for index, span in retained_rows}
    while True:
        runs = _overlap_runs(sorted(spans.items()))
        if not runs:
            partition_count = 0
            break
        partitioned_runs: list[dict[int, TextSpan]] = []
        infeasible_indices: set[int] = set()
        for run in runs:
            partitioned = _partition_run(run)
            if partitioned is None:
                infeasible_indices.update(index for index, _ in run)
            else:
                partitioned_runs.append(partitioned)
        if infeasible_indices:
            abstained.update(infeasible_indices)
            for index in infeasible_indices:
                spans.pop(index)
            continue
        for partitioned in partitioned_runs:
            spans.update(partitioned)
        partition_count = sum(len(run) - 1 for run in runs)
        break

    result: dict[int, CanonicalStatementLocation] = {}
    for index, span in sorted(spans.items()):
        original = locations[index]
        result[index] = (
            original
            if span == original.span
            else CanonicalStatementLocation.from_exact_document_span(
                markdown_text,
                span,
                anomalies=("residual_overlap_partitioned",),
            )
        )

    return ResidualGeometryResult(
        locations=result,
        partition_count=partition_count,
        abstained_count=len(abstained),
    )


__all__ = [
    "ResidualGeometryResult",
    "partition_overlapping_locations",
    "span_contains",
    "spans_intersect",
]
