"""Selection response draft DTO serialization tests."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast
from uuid import uuid4

import pytest

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.schemas import SelectionResolvePageRequest, SelectionStatementContext
from app.documents.selection.response_drafts import (
    ResolvedSelectionDraft,
    SelectionDebugMetricsDraft,
    SelectionStatementDraft,
    statement_expanded_resolution_method,
)
from app.documents.regions import AppLineRegion, AppPdfRegion
from app.selection.geometry import StrictSelectionRect
from app.statement_index.schemas import (
    CanonicalStatementSpan,
    StatementIndexRecord,
    StatementPageCoverage,
)
from app.statement_index.types import statement_markdown_location
from doc_processing.selection.resolution import (
    BASE_SELECTION_RESOLUTION_METHODS,
    MatchedBlocksByPage,
    SelectionLineRegion,
    SelectionOffsets,
)
from tests.selection_result_builders import selection_resolution_result


def _statement_index_record(
    *,
    statement_index: int = 7,
    statement_type: str = "Lemma",
    author_label: str | None = "2",
    system_number: str = "2",
    labels: list[dict[str, str]] | None = None,
    references: list[int] | None = None,
    used_by: list[int] | None = None,
) -> StatementIndexRecord:
    return StatementIndexRecord(
        id=uuid4(),
        document_id=uuid4(),
        statement_index=statement_index,
        statement_type=statement_type,
        author_label=author_label,
        system_number=system_number,
        statement_text="Lemma 2. Every compact set is closed.",
        proof_text="Proof. Use the open cover definition.",
        labels=(
            labels
            if labels is not None
            else [{"kind": "author_label", "type": "lemma", "label": "2"}]
        ),
        source_span=CanonicalStatementSpan(
            start_offset=10,
            end_offset=45,
            start_line=1,
            end_line=2,
        ),
        page_coverage=StatementPageCoverage(indices=(0,)),
        pdf_regions=[AppPdfRegion(page_index=0, bbox_2d=(0.0, 0.0, 100.0, 20.0))],
        line_regions=[
            AppLineRegion(
                page_index=0,
                bbox_2d=(0.0, 0.0, 100.0, 20.0),
                global_line_index=4,
                block_index=1,
                line_index=2,
            )
        ],
        proof_source_span=CanonicalStatementSpan(
            start_offset=46,
            end_offset=83,
            start_line=3,
            end_line=4,
        ),
        proof_page_coverage=StatementPageCoverage(indices=(0,)),
        proof_pdf_regions=[
            AppPdfRegion(page_index=0, bbox_2d=(0.0, 20.0, 100.0, 40.0))
        ],
        proof_line_regions=[
            AppLineRegion(
                page_index=0,
                bbox_2d=(0.0, 20.0, 100.0, 40.0),
                global_line_index=5,
                block_index=1,
                line_index=3,
            )
        ],
        equations=[],
        references=references if references is not None else [1, 2],
        used_by=used_by if used_by is not None else [9],
    )


def test_resolved_selection_draft_raw_fallback_has_no_statement_metadata() -> None:
    document_id = uuid4()
    draft = ResolvedSelectionDraft.raw_fallback(document_id, "raw text")
    result = draft.to_payload()

    response = draft.to_response(
        fallback_pages=[
            SelectionResolvePageRequest(
                page_index=3,
                rects=[StrictSelectionRect(x0=1, y0=2, x1=3, y1=4)],
            )
        ]
    )
    assert response.model_dump(mode="python") == {
        "document_id": document_id,
        "text": "raw text",
        "pages": [
            {
                "page_index": 3,
                "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
            }
        ],
        "sentence_indices": [],
        "source_offsets": {"start": None, "end": None},
    }
    assert result["document_id"] == document_id
    assert result["text"] == "raw text"
    assert result["raw_pdf_text"] == "raw text"
    assert result["sentence_indices"] == []
    assert result["source_offsets"] == {"start": None, "end": None}
    assert result["matched_page_indices"] == []
    assert result["line_regions"] == []
    assert result["matched_blocks_by_page"] == []
    assert result["text_match_score"] == 0.0
    assert result["resolution_method"] == "raw_pdf_text"
    assert result["statements"] == []
    assert result["selection_expansion"] is None
    assert result["resolved_pages"] is None
    assert result["debug_metrics"] == {
        "resolution_method": "raw_pdf_text",
        "final_resolution_method": "raw_pdf_text",
        "text_match_score": 0.0,
        "raw_text_length": len("raw text"),
        "resolved_text_length": len("raw text"),
        "selected_line_count": 0,
        "mapped_line_count": 0,
        "raw_line_count": 0,
        "selected_page_indices": [],
        "preserved_raw_edges": False,
        "fell_back_to_raw": True,
        "partial_line_expanded": False,
        "partial_line_expansion_count": 0,
        "has_source_offsets": False,
        "statement_expanded": False,
        "text_match_score_semantics": (
            "legacy_sequence_matcher_ratio_v1_not_used_for_policy"
        ),
        "raw_coverage": 0.0,
        "candidate_excess_token_count": 0,
        "candidate_excess_ratio": 0.0,
        "candidate_extra_token_budget": 12,
        "unmatched_raw_only_at_edges": False,
        "raw_edge_outcome_reason": "empty_candidate_used_raw",
        "ordered_correspondence_count": 0,
        "raw_edge_policy_id": "selection-directional-evidence-v2",
        "normalization_profile_id": "rendered-alignment-tokens-v1",
        "partial_line_outcome": "not_applicable",
        "partial_line_ambiguous": False,
        "partial_line_genuinely_partial_width": False,
        "inpainting_gap_count": 0,
        "inpainting_accepted_gap_count": 0,
        "inpainting_rejected_gap_count": 0,
        "inpainting_crossing_gap_count": 0,
        "inpainting_over_budget_gap_count": 0,
    }


def test_resolved_selection_draft_maps_typed_result_to_response_shape() -> None:
    statement_draft = SelectionStatementDraft(
        statement_index=7,
        name="Lemma 2",
        statement_type="Lemma",
        author_label="2",
        system_number="8",
        labels=[{"kind": "author_label", "type": "lemma", "label": "2"}],
        references=[1],
        used_by=[9],
        reference_names=["Theorem 1"],
        used_by_names=["Corollary 9"],
        matched_parts=["statement"],
        coverage=0.123456,
        markdown_location=statement_markdown_location(
            start_line=10,
            end_line=12,
            start_offset=3,
            end_offset=14,
        ),
        proof_markdown_location=statement_markdown_location(
            start_line=13,
            end_line=20,
            start_offset=15,
            end_offset=40,
        ),
    )
    draft = ResolvedSelectionDraft.from_resolution_result(
        document_id=uuid4(),
        result=selection_resolution_result(
            text="mapped text",
            raw_pdf_text="raw text",
            source_offsets=SelectionOffsets(start=3, end=14),
            sentence_indices=(2,),
            matched_page_indices=(1,),
            line_regions=(
                SelectionLineRegion(
                    page_index=1,
                    block_index=4,
                    line_index=5,
                    global_line_index=9,
                    bbox_2d=(0.0, 1.0, 2.0, 3.0),
                    text_excerpt="mapped text",
                    match_modes=("direct",),
                ),
            ),
            matched_blocks_by_page=(
                MatchedBlocksByPage(page_index=1, block_indices=(4,)),
            ),
            selected_page_indices=(1,),
        ),
    )
    draft = replace(draft, statements=[statement_draft])
    payload = draft.to_payload()

    assert draft.line_regions == [
        AppLineRegion(
            page_index=1,
            block_index=4,
            line_index=5,
            global_line_index=9,
            bbox_2d=(0.0, 1.0, 2.0, 3.0),
        )
    ]
    assert payload["text"] == "mapped text"
    assert payload["raw_pdf_text"] == "raw text"
    assert payload["sentence_indices"] == [2]
    assert payload["source_offsets"] == {"start": 3, "end": 14}
    assert payload["matched_page_indices"] == [1]
    assert payload["line_regions"] == [
        {
            "page_index": 1,
            "block_index": 4,
            "line_index": 5,
            "global_line_index": 9,
            "bbox_2d": [0.0, 1.0, 2.0, 3.0],
        }
    ]
    assert payload["matched_blocks_by_page"] == [
        {"page_index": 1, "block_indices": [4]}
    ]
    assert payload["statements"] == [statement_draft.to_payload()]
    assert set(payload["statements"][0]) == set(SelectionStatementContext.model_fields)
    response = draft.to_response(fallback_pages=[])
    assert response.model_dump(mode="python") == {
        "document_id": draft.document_id,
        "text": "mapped text",
        "pages": [
            {
                "page_index": 1,
                "rects": [{"x0": 0.0, "y0": 1.0, "x1": 2.0, "y1": 3.0}],
            }
        ],
        "sentence_indices": [2],
        "source_offsets": {"start": 3, "end": 14},
    }


def test_selection_debug_metrics_draft_updates_selection_state() -> None:
    metrics = SelectionDebugMetricsDraft.from_resolution_metrics(
        selection_resolution_result(
            text="short",
            raw_pdf_text="short",
            selected_page_indices=(0,),
        ).debug_metrics
    )

    updated = metrics.with_selection_state(
        text="expanded text",
        offsets=SelectionOffsets(start=2, end=15),
        final_resolution_method="alignment_statement_expanded",
        statement_expanded=True,
        expanded_statement_indices=[7, 9],
    )

    assert updated is not metrics
    assert updated.resolved_text_length == len("expanded text")
    assert updated.has_source_offsets is True
    assert updated.final_resolution_method == "alignment_statement_expanded"
    assert updated.statement_expanded is True
    assert updated.expanded_statement_indices == [7, 9]
    assert updated.to_payload()["expanded_statement_indices"] == [7, 9]

    unchanged_indices = updated.with_selection_state(
        text="x",
        offsets=SelectionOffsets(start=None, end=None),
        final_resolution_method="raw_pdf_text",
        statement_expanded=False,
    )

    assert unchanged_indices.expanded_statement_indices == [7, 9]
    assert unchanged_indices.resolved_text_length == 1
    assert unchanged_indices.has_source_offsets is False


def test_statement_expanded_resolution_method_maps_each_base_method() -> None:
    assert {
        method: statement_expanded_resolution_method(method)
        for method in BASE_SELECTION_RESOLUTION_METHODS
    } == {
        "alignment": "alignment_statement_expanded",
        "alignment_mixed": "alignment_mixed_statement_expanded",
        "raw_pdf_text": "raw_pdf_text_statement_expanded",
    }


def test_statement_expanded_resolution_method_rejects_already_expanded_method() -> None:
    with pytest.raises(DocumentSelectionInvariantError, match="unexpanded base"):
        statement_expanded_resolution_method("alignment_statement_expanded")


@pytest.mark.parametrize(
    "field_name",
    ["resolution_method", "final_resolution_method"],
)
def test_selection_debug_metrics_draft_rejects_invalid_resolution_methods(
    field_name: str,
) -> None:
    resolution = selection_resolution_result(text="short").debug_metrics
    values: dict[str, Any] = {
        "resolution": resolution,
        "final_resolution_method": "alignment",
        "resolved_text_length": 5,
        "has_source_offsets": False,
        "statement_expanded": False,
    }
    if field_name == "resolution_method":
        values["resolution"] = replace(
            resolution,
            resolution_method=cast(Any, "alignment_unknown"),
        )
    else:
        values[field_name] = "alignment_unknown"

    with pytest.raises(DocumentSelectionInvariantError, match=field_name):
        SelectionDebugMetricsDraft(**values)


def test_selection_debug_metrics_update_rejects_invalid_final_method() -> None:
    metrics = SelectionDebugMetricsDraft.from_resolution_metrics(
        selection_resolution_result(text="short").debug_metrics
    )

    with pytest.raises(
        DocumentSelectionInvariantError, match="final_resolution_method"
    ):
        metrics.with_selection_state(
            text="expanded",
            offsets=SelectionOffsets(start=0, end=8),
            final_resolution_method=cast(Any, "alignment_unknown"),
            statement_expanded=True,
        )


def test_resolved_selection_draft_rejects_invalid_resolution_method() -> None:
    with pytest.raises(DocumentSelectionInvariantError, match="resolution_method"):
        ResolvedSelectionDraft(
            document_id=uuid4(),
            text="text",
            raw_pdf_text="text",
            sentence_indices=[],
            source_offsets=SelectionOffsets(start=None, end=None),
            matched_page_indices=[],
            line_regions=[],
            matched_blocks_by_page=[],
            resolution_method=cast(Any, "alignment_unknown"),
        )


def test_selection_statement_draft_serializes_selection_response_fields_only() -> None:
    matched_parts = ["statement"]
    statement = _statement_index_record(
        labels=[{"kind": "author_label", "type": "lemma", "label": "2"}],
        references=[1, 2],
        used_by=[9],
    )

    draft = SelectionStatementDraft.from_statement(
        statement,
        name="Lemma 2",
        reference_names=["Theorem 1", "Definition 2"],
        used_by_names=["Corollary 9"],
        matched_parts=matched_parts,
        coverage=0.987654,
    )
    matched_parts.append("proof")
    statement.labels.append({"label": "mutated"})
    statement.references.append(99)
    statement.used_by.append(100)
    payload = draft.to_payload()

    assert not isinstance(draft, dict)
    assert set(payload) == set(SelectionStatementContext.model_fields)
    assert payload == {
        "statement_index": 7,
        "name": "Lemma 2",
        "statement_type": "Lemma",
        "author_label": "2",
        "system_number": "2",
        "labels": [{"kind": "author_label", "type": "lemma", "label": "2"}],
        "references": [1, 2],
        "used_by": [9],
        "reference_names": ["Theorem 1", "Definition 2"],
        "used_by_names": ["Corollary 9"],
        "matched_parts": ["statement"],
        "coverage": 0.9877,
        "statement_coverage": 0.0,
        "proof_coverage": 0.0,
        "record_coverage": 0.9877,
        "selection_precision": 0.0,
        "coverage_method": "offsets",
        "markdown_location": {
            "start_line": 1,
            "end_line": 2,
            "start_offset": 10,
            "end_offset": 45,
        },
        "proof_markdown_location": {
            "start_line": 3,
            "end_line": 4,
            "start_offset": 46,
            "end_offset": 83,
        },
    }
    assert {
        "pdf_regions",
        "line_regions",
        "statement",
        "proof",
        "markdown_start_offset",
        "markdown_end_offset",
        "markdown_start_line",
        "markdown_end_line",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
        "page_indices",
        "proof_markdown_start_offset",
        "proof_markdown_end_offset",
        "proof_page_indices",
    }.isdisjoint(payload)

    contradictory = dict(payload)
    contradictory["record_coverage"] = 0.25
    with pytest.raises(ValueError, match="coverage and record_coverage"):
        SelectionStatementContext(**contradictory)
