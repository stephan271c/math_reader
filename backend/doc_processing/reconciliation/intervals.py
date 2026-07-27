"""Public interval facts shared by reconciliation admission policies."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from doc_processing.text_spans import TextSpan


@dataclass(frozen=True, slots=True)
class SpanIndex:
    """Immutable overlap and document-order facts for positioned spans."""

    starts: tuple[int, ...]
    prefix_max_ends: tuple[int, ...]
    suffix_min_positions: tuple[int, ...]
    ends: tuple[int, ...]
    prefix_max_positions: tuple[int, ...]

    @classmethod
    def build(cls, spans: Iterable[tuple[TextSpan, int]]) -> SpanIndex:
        positioned = tuple(spans)
        by_start = sorted(
            positioned,
            key=lambda item: (item[0].start, item[0].end, item[1]),
        )
        starts = tuple(span.start for span, _ in by_start)
        prefix_max_ends: list[int] = []
        current_max_end = -1
        for span, _ in by_start:
            current_max_end = max(current_max_end, span.end)
            prefix_max_ends.append(current_max_end)

        suffix_min_positions = [0] * len(by_start)
        current_min_position = 0
        for index in range(len(by_start) - 1, -1, -1):
            position = by_start[index][1]
            current_min_position = (
                position
                if index == len(by_start) - 1
                else min(current_min_position, position)
            )
            suffix_min_positions[index] = current_min_position

        by_end = sorted(
            positioned,
            key=lambda item: (item[0].end, item[0].start, item[1]),
        )
        ends = tuple(span.end for span, _ in by_end)
        prefix_max_positions: list[int] = []
        current_max_position = -1
        for _, position in by_end:
            current_max_position = max(current_max_position, position)
            prefix_max_positions.append(current_max_position)

        return cls(
            starts=starts,
            prefix_max_ends=tuple(prefix_max_ends),
            suffix_min_positions=tuple(suffix_min_positions),
            ends=ends,
            prefix_max_positions=tuple(prefix_max_positions),
        )

    def overlaps(self, span: TextSpan) -> bool:
        candidate_count = bisect_left(self.starts, span.end)
        return (
            candidate_count > 0
            and self.prefix_max_ends[candidate_count - 1] > span.start
        )

    def insertion_slot(
        self,
        span: TextSpan,
        *,
        row_count: int,
    ) -> tuple[int | None, str | None]:
        before_count = bisect_right(self.ends, span.start)
        lower = self.prefix_max_positions[before_count - 1] + 1 if before_count else 0
        after_index = bisect_left(self.starts, span.end)
        upper = (
            self.suffix_min_positions[after_index]
            if after_index < len(self.starts)
            else row_count
        )
        if lower != upper:
            return None, "canonical spans do not prove a unique insertion point"
        return lower, None


def conflicting_span_indices(spans: Mapping[int, TextSpan]) -> set[int]:
    """Return every member of each overlapping interval component.

    Half-open intervals that only touch are adjacent, not conflicting.
    """

    ordered = sorted(
        spans.items(),
        key=lambda item: (item[1].start, item[1].end, item[0]),
    )
    conflicting: set[int] = set()
    component: list[int] = []
    component_end = -1
    for identity, span in ordered:
        if component and span.start >= component_end:
            if len(component) > 1:
                conflicting.update(component)
            component = []
        component.append(identity)
        component_end = max(component_end, span.end) if len(component) > 1 else span.end
    if len(component) > 1:
        conflicting.update(component)
    return conflicting
