"""Compact selection response draft tests."""

from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.documents.regions import AppLineRegion
from app.documents.schemas import (
    ResolvedSelectionResponse,
    SelectionResolvePageRequest,
)
from app.documents.selection.response_drafts import ResolvedSelectionDraft
from app.selection.contracts import SelectionOffsetRange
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


def test_zero_area_final_bbox_falls_back_to_exact_request_geometry() -> None:
    document_id = uuid4()
    draft = ResolvedSelectionDraft(
        document_id=document_id,
        text="resolved text",
        sentence_indices=[4],
        source_offsets=SelectionOffsets(start=10, end=20),
        line_regions=[AppLineRegion(page_index=0, bbox_2d=(1.0, 2.0, 1.0, 4.0))],
    )
    fallback_pages = [
        SelectionResolvePageRequest(
            page_index=3,
            rects=[StrictSelectionRect(x0=10, y0=20, x1=30, y1=40)],
        )
    ]

    response = draft.to_response(fallback_pages=fallback_pages)

    assert response.text == "resolved text"
    assert response.sentence_indices == [4]
    assert response.source_offsets == SelectionOffsetRange(start=10, end=20)
    assert [page.model_dump(mode="python") for page in response.pages] == [
        page.model_dump(mode="python") for page in fallback_pages
    ]


def test_incomplete_multi_page_projection_falls_back_wholesale() -> None:
    document_id = uuid4()
    draft = ResolvedSelectionDraft(
        document_id=document_id,
        text="expanded text",
        sentence_indices=[1, 2],
        source_offsets=SelectionOffsets(start=4, end=30),
        line_regions=[
            AppLineRegion(page_index=0, bbox_2d=(0.0, 0.0, 10.0, 10.0)),
            AppLineRegion(
                page_index=1,
                bbox_2d=None,
                global_line_index=8,
            ),
        ],
    )
    fallback_pages = [
        SelectionResolvePageRequest(
            page_index=6,
            rects=[StrictSelectionRect(x0=1, y0=2, x1=3, y1=4)],
        ),
        SelectionResolvePageRequest(
            page_index=7,
            rects=[StrictSelectionRect(x0=5, y0=6, x1=8, y1=10)],
        ),
    ]

    response = draft.to_response(fallback_pages=fallback_pages)

    assert [page.model_dump(mode="python") for page in response.pages] == [
        page.model_dump(mode="python") for page in fallback_pages
    ]
    assert all(page.page_index not in {0, 1} for page in response.pages)


def test_complete_final_geometry_keeps_every_box_in_page_order() -> None:
    draft = ResolvedSelectionDraft(
        document_id=uuid4(),
        text="expanded text",
        sentence_indices=[0],
        source_offsets=SelectionOffsets(start=0, end=13),
        line_regions=[
            AppLineRegion(page_index=2, bbox_2d=(20.0, 21.0, 22.0, 23.0)),
            AppLineRegion(page_index=0, bbox_2d=(1.0, 2.0, 3.0, 4.0)),
            AppLineRegion(page_index=2, bbox_2d=(24.0, 25.0, 26.0, 27.0)),
        ],
    )

    response = draft.to_response(
        fallback_pages=[
            SelectionResolvePageRequest(
                page_index=9,
                rects=[StrictSelectionRect(x0=1, y0=1, x1=2, y1=2)],
            )
        ]
    )

    assert response.model_dump(mode="python")["pages"] == [
        {
            "page_index": 0,
            "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
        },
        {
            "page_index": 2,
            "rects": [
                {"x0": 20.0, "y0": 21.0, "x1": 22.0, "y1": 23.0},
                {"x0": 24.0, "y0": 25.0, "x1": 26.0, "y1": 27.0},
            ],
        },
    ]


@pytest.mark.parametrize(
    "rect",
    [
        {"x0": 1.0, "y0": 2.0, "x1": 1.0, "y1": 4.0},
        {"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 2.0},
        {"x0": 3.0, "y0": 2.0, "x1": 1.0, "y1": 4.0},
        {"x0": 1.0, "y0": 4.0, "x1": 3.0, "y1": 2.0},
        {"x0": float("nan"), "y0": 2.0, "x1": 3.0, "y1": 4.0},
        {"x0": 1.0, "y0": 2.0, "x1": float("inf"), "y1": 4.0},
    ],
)
def test_compact_response_rejects_non_drawable_rectangles(
    rect: dict[str, float],
) -> None:
    with pytest.raises(ValidationError):
        ResolvedSelectionResponse(
            document_id=uuid4(),
            text="resolved text",
            pages=[{"page_index": 0, "rects": [rect]}],
            sentence_indices=[],
            source_offsets=SelectionOffsetRange(start=None, end=None),
        )


def test_compact_response_requires_drawable_geometry_on_every_page() -> None:
    with pytest.raises(ValidationError):
        ResolvedSelectionResponse(
            document_id=uuid4(),
            text="resolved text",
            pages=[{"page_index": 0, "rects": []}],
            sentence_indices=[],
            source_offsets=SelectionOffsetRange(start=None, end=None),
        )
