"""Selection response draft DTO serialization tests."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast
from uuid import uuid4

import pytest

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.schemas import SelectionStatementContext
from app.documents.selection.response_drafts import (
    ResolvedSelectionDraft,
    SelectionDebugMetricsDraft,
    SelectionStatementDraft,
    statement_expanded_resolution_method,
)
from app.region_geometry import AppLineRegion, AppPdfRegion
from app.statement_index.schemas import StatementIndexRecord
from app.statement_index.types import statement_markdown_location
from doc_processing.selection.resolution import (
    BASE_SELECTION_RESOLUTION_METHODS,
    MatchedBlocksByPage,
    SelectionAlignmentInvariantError,
    SelectionLineRegion,
    SelectionOffsets,
)
from tests.selection_result_builders import selection_resolution_result


def _statement_index_record(
    *,
    statement_index: int = 7,
    statement_type: str | None = "Lemma",
    author_label: str | None = "2",
    system_number: str | None = None,
    labels: list[dict[str, str]] | None = None,
    references: list[int] | None = None,
    used_by: list[int] | None = None,
) -> StatementIndexRecord:
    return StatementIndexRecord(
        id=object(),
        document_id=uuid4(),
        statement_index=statement_index,
        statement_type=statement_type,
        author_label=author_label,
        system_number=system_number,
        statement_text="Lemma 2. Every compact set is closed.",
        proof_text="Proof. Use the open cover definition.",
        labels=labels if labels is not None else [{"label": "Lemma 2"}],
        markdown_start_offset=10,
        markdown_end_offset=45,
        markdown_start_line=1,
        markdown_end_line=2,
        page_start_index=0,
        page_end_index=0,
        page_indices=[0],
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
        proof_markdown_start_offset=46,
        proof_markdown_end_offset=83,
        proof_markdown_start_line=3,
        proof_markdown_end_line=4,
        proof_page_start_index=0,
        proof_page_end_index=0,
        proof_page_indices=[0],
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

    assert draft.to_response().model_dump(mode="python") == result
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
    }


def test_resolved_selection_draft_maps_typed_result_to_response_shape() -> None:
    statement_draft = SelectionStatementDraft(
        statement_index=7,
        name="Lemma 2",
        statement_type="Lemma",
        author_label="2",
        system_number=None,
        labels=[{"label": "Lemma 2"}],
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
    assert draft.to_response().model_dump(mode="python") == payload


def test_resolved_selection_draft_rejects_page_less_line_regions() -> None:
    with pytest.raises(SelectionAlignmentInvariantError, match="page_index"):
        SelectionLineRegion(
            page_index=None,
            block_index=4,
            line_index=5,
            global_line_index=9,
            bbox_2d=(0.0, 1.0, 2.0, 3.0),
            text_excerpt="mapped text",
            match_modes=("direct",),
        )


def test_selection_debug_metrics_draft_updates_selection_state() -> None:
    metrics = SelectionDebugMetricsDraft(
        resolution_method="alignment",
        final_resolution_method="alignment",
        text_match_score=0.75,
        raw_text_length=20,
        resolved_text_length=5,
        selected_line_count=1,
        mapped_line_count=1,
        raw_line_count=0,
        selected_page_indices=[0],
        preserved_raw_edges=False,
        fell_back_to_raw=False,
        partial_line_expanded=False,
        partial_line_expansion_count=0,
        has_source_offsets=False,
        statement_expanded=False,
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
    values: dict[str, Any] = {
        "resolution_method": "alignment",
        "final_resolution_method": "alignment",
        "text_match_score": 0.75,
        "raw_text_length": 20,
        "resolved_text_length": 5,
        "selected_line_count": 1,
        "mapped_line_count": 1,
        "raw_line_count": 0,
        "selected_page_indices": [0],
        "preserved_raw_edges": False,
        "fell_back_to_raw": False,
        "partial_line_expanded": False,
        "partial_line_expansion_count": 0,
        "has_source_offsets": False,
        "statement_expanded": False,
    }
    values[field_name] = "alignment_unknown"

    with pytest.raises(DocumentSelectionInvariantError, match=field_name):
        SelectionDebugMetricsDraft(**values)


def test_selection_debug_metrics_update_rejects_invalid_final_method() -> None:
    metrics = SelectionDebugMetricsDraft(
        resolution_method="alignment",
        final_resolution_method="alignment",
        text_match_score=0.75,
        raw_text_length=20,
        resolved_text_length=5,
        selected_line_count=1,
        mapped_line_count=1,
        raw_line_count=0,
        selected_page_indices=[0],
        preserved_raw_edges=False,
        fell_back_to_raw=False,
        partial_line_expanded=False,
        partial_line_expansion_count=0,
        has_source_offsets=False,
        statement_expanded=False,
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
            text_match_score=0.0,
            resolution_method=cast(Any, "alignment_unknown"),
        )


def test_selection_statement_draft_serializes_selection_response_fields_only() -> None:
    matched_parts = ["statement"]
    statement = _statement_index_record(
        labels=[{"label": "Lemma 2"}],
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
        "system_number": None,
        "labels": [{"label": "Lemma 2"}],
        "references": [1, 2],
        "used_by": [9],
        "reference_names": ["Theorem 1", "Definition 2"],
        "used_by_names": ["Corollary 9"],
        "matched_parts": ["statement"],
        "coverage": 0.9877,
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
