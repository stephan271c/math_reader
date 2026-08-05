from __future__ import annotations

import json

import pytest

from doc_processing.extraction.statement_location import LocatedSpan
from doc_processing.research_pipeline.s06_analysis.statement_location_audit import (
    StatementLocationGold,
    StatementLocationReviewRow,
    evaluate_statement_location_rows,
)
from doc_processing.statement_span_validation import classify_statement_span_text


def test_statement_location_review_row_and_metrics_are_deterministic() -> None:
    location = LocatedSpan(
        source_span=(10, 20),
        document_span=(10, 20),
        location_method="aligned_two_sided",
        start_evidence="ordered_alignment",
        end_evidence="ordered_alignment",
    )
    row = StatementLocationReviewRow(
        paper_id="paper-1",
        split="evaluation",
        statement_id="s1",
        statement_text="alpha beta",
        extraction_part="chunk-1",
        markdown_context="alpha beta",
        context_start=10,
        legacy_span=(11, 20),
        challenger=location,
        content_validation=classify_statement_span_text(
            ocr_slice="alpha beta",
            statement_text="alpha beta",
        ),
        gold=StatementLocationGold(11, 20, "correct"),
    )

    serialized = json.dumps(row.as_dict(), sort_keys=True, separators=(",", ":"))
    assert serialized == json.dumps(
        row.as_dict(), sort_keys=True, separators=(",", ":")
    )
    assert row.as_dict()["consumer_eligibility"] == {
        "atomic_chunk_protection": True,
        "best_effort_highlight": True,
        "canonical_offsets": True,
    }
    metrics = evaluate_statement_location_rows([row])
    assert metrics["usable_offset_rate"] == 1.0
    assert metrics["boundary_within"]["3"] == 1.0
    assert metrics["legacy"]["boundary_within"]["0"] == 1.0
    assert metrics["challenger_minus_legacy"]["boundary_within"]["0"] == -1.0
    assert metrics["by_method"]["aligned_two_sided"]["labeled"] == 1


def test_statement_location_metrics_accept_boundary_ranges_and_review_flags() -> None:
    location = LocatedSpan(
        source_span=(10, 21),
        document_span=(10, 21),
        location_method="bounded_one_sided",
        start_evidence="paragraph_boundary",
        end_evidence="proof_boundary",
    )
    row = StatementLocationReviewRow(
        paper_id="paper-2",
        split="evaluation",
        statement_id="s2",
        statement_text="alpha beta",
        extraction_part="chunk-2",
        markdown_context="alpha beta",
        context_start=10,
        legacy_span=None,
        challenger=location,
        content_validation=classify_statement_span_text(
            ocr_slice="alpha beta",
            statement_text="alpha beta",
        ),
        gold=StatementLocationGold(
            None,
            None,
            "acceptable_range",
            acceptable_start_range=(9, 11),
            acceptable_end_range=(20, 22),
            usable=True,
            overreach=False,
            underreach=False,
        ),
    )

    metrics = evaluate_statement_location_rows([row])

    assert metrics["boundary_within"]["0"] == 1.0
    assert metrics["overreach_rate"] == 0.0
    assert metrics["underreach_rate"] == 0.0


def test_statement_location_contract_rejects_missing_or_contradictory_evidence() -> (
    None
):
    with pytest.raises(ValueError, match="label"):
        StatementLocationGold(1, 2, "")
    with pytest.raises(ValueError, match="within acceptable ranges"):
        StatementLocationGold(
            1,
            5,
            "reviewed",
            acceptable_start_range=(2, 3),
            acceptable_end_range=(4, 6),
        )
