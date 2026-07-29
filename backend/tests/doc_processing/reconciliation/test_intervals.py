from __future__ import annotations

from dataclasses import replace

from doc_processing.reconciliation.intervals import (
    SpanIndex,
    conflicting_span_indices,
)
from doc_processing.text_spans import TextSpan


def test_span_index_has_logarithmic_lookup_work_for_1024_intervals() -> None:
    spans = [(TextSpan(index * 10, index * 10 + 5), index) for index in range(1024)]
    span_index = SpanIndex.build(spans)

    class _CountingStarts(tuple):
        reads = 0

        def __getitem__(self, key):  # type: ignore[no-untyped-def]
            if isinstance(key, int):
                type(self).reads += 1
            return super().__getitem__(key)

    counting_starts = _CountingStarts(span_index.starts)
    bounded_index = replace(span_index, starts=counting_starts)

    assert bounded_index.overlaps(TextSpan(10_235, 10_239)) is False
    assert counting_starts.reads <= 11


def test_conflicting_span_components_include_chains_but_not_adjacency() -> None:
    assert conflicting_span_indices(
        {
            0: TextSpan(0, 10),
            1: TextSpan(8, 20),
            2: TextSpan(19, 25),
            3: TextSpan(25, 30),
            4: TextSpan(40, 50),
        }
    ) == {0, 1, 2}


def test_span_index_preserves_missing_location_insertion_ambiguity() -> None:
    span_index = SpanIndex.build(
        [(TextSpan(0, 10), 0), (TextSpan(30, 40), 2)]
    )

    assert span_index.insertion_slot(TextSpan(15, 20), row_count=3) == (
        None,
        "canonical spans do not prove a unique insertion point",
    )
    assert span_index.insertion_slot(TextSpan(40, 50), row_count=3) == (3, None)
