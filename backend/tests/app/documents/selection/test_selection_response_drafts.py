"""Compact selection response draft tests."""

from __future__ import annotations

from uuid import uuid4

from app.documents.regions import AppLineRegion
from app.documents.schemas import SelectionResolvePageRequest
from app.documents.selection.response_drafts import ResolvedSelectionDraft
from app.selection.geometry import StrictSelectionRect
from doc_processing.selection.resolution import SelectionLineRegion, SelectionOffsets
from tests.selection_result_builders import selection_resolution_result


def test_resolved_selection_draft_raw_fallback_uses_request_geometry() -> None:
    document_id = uuid4()
    draft = ResolvedSelectionDraft.raw_fallback(document_id, "raw text")

    response = draft.to_response(
        fallback_pages=[
            SelectionResolvePageRequest(
                page_index=3,
                rects=[StrictSelectionRect(x0=1, y0=2, x1=3, y1=4)],
            )
        ]
    )

    assert draft.text == "raw text"
    assert draft.sentence_indices == []
    assert draft.source_offsets == SelectionOffsets(start=None, end=None)
    assert draft.line_regions == []
    assert draft.resolved_pages is None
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


def test_resolved_selection_draft_maps_typed_result_to_compact_response() -> None:
    document_id = uuid4()
    draft = ResolvedSelectionDraft.from_resolution_result(
        document_id=document_id,
        result=selection_resolution_result(
            text="mapped text",
            raw_pdf_text="raw text",
            source_offsets=SelectionOffsets(start=3, end=14),
            sentence_indices=(2,),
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
            selected_page_indices=(1,),
        ),
    )

    assert draft.text == "mapped text"
    assert draft.sentence_indices == [2]
    assert draft.source_offsets == SelectionOffsets(start=3, end=14)
    assert draft.line_regions == [
        AppLineRegion(
            page_index=1,
            block_index=4,
            line_index=5,
            global_line_index=9,
            bbox_2d=(0.0, 1.0, 2.0, 3.0),
        )
    ]
    assert draft.to_response(fallback_pages=[]).model_dump(mode="python") == {
        "document_id": document_id,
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
