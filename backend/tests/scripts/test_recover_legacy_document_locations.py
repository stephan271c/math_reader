from __future__ import annotations

from app.statement_index.sanitization import AppResolvedStatements
from scripts.recover_legacy_document import (
    _publishable_statements,
    _select_replay_location_ranges,
)


def _best_effort_location(*spans: tuple[int, int]) -> dict[str, object]:
    return {
        "schema_version": "statement-location-v1",
        "text_locations": [
            {
                "source_kind": "statement",
                "source_order": source_order,
                "span": {"start_offset": start, "end_offset": end},
                "role": "best_effort",
                "navigation": True,
                "atomic_chunk_protection": True,
            }
            for source_order, (start, end) in enumerate(spans)
        ],
        "geometry_slices": [],
    }


def test_recovery_promotes_one_best_effort_span_and_filters_only_missing_targets() -> (
    None
):
    resolved = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "system_number": "1",
                "statement": "Selected fragment",
                "markdown_start_offset": None,
                "markdown_end_offset": None,
                "statement_location": _best_effort_location((4, 20), (40, 55)),
                "references": [1],
            },
            {
                "index": 1,
                "type": "Theorem",
                "system_number": "2",
                "statement": "Unsupported row",
                "markdown_start_offset": None,
                "markdown_end_offset": None,
                "references": [0],
            },
        ]
    }

    selected = _select_replay_location_ranges(resolved)
    rows = selected["statements"]
    assert rows[0]["markdown_start_offset"] == 4
    assert rows[0]["markdown_end_offset"] == 20
    assert rows[1]["markdown_start_offset"] is None

    publishable, unlocated_count, _omitted_proofs = _publishable_statements(
        AppResolvedStatements.from_pipeline_payload(selected)
    )
    [published] = publishable.as_dict()["statements"]
    assert published["index"] == 0
    assert published["references"] == []
    assert "statement_location" not in published
    assert unlocated_count == 1
