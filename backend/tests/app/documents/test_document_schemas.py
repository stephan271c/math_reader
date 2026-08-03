from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from app.documents.schemas import (
    DocumentChatAnchorCreate,
    DocumentChatAnchorPageCreate,
    DocumentStatementLinesCitationTarget,
    DocumentStatementPdfCitationTarget,
)
from app.selection.contracts import SelectionOffsetRange
from app.selection.geometry import StrictSelectionRect
from app.selection.sentence_indices import SentenceIndex


SENTENCE_INDEX_ADAPTER = TypeAdapter(SentenceIndex)


def _region(index: int) -> dict[str, object]:
    return {"page_index": index, "bbox_2d": [0, 0, 1, 1]}


def _valid_anchor_body(**overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "thread_id": str(uuid4()),
        "selected_text": "selected integral",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}],
            }
        ],
    }
    body.update(overrides)
    return body


def test_document_chat_anchor_create_schema_accepts_composed_payload() -> None:
    anchor = DocumentChatAnchorCreate.model_validate(
        _valid_anchor_body(
            source_offsets={"start": 10, "end": 20},
            sentence_indices=[0, 2],
        )
    )

    assert anchor.thread_id is not None
    assert anchor.pages[0].page_index == 0
    assert anchor.pages[0].rects[0].x1 == 10
    assert anchor.source_offsets == SelectionOffsetRange(start=10, end=20)
    assert type(anchor.source_offsets) is SelectionOffsetRange
    assert anchor.sentence_indices == [0, 2]


def test_statement_lines_citation_target_rejects_more_than_64_regions() -> None:
    with pytest.raises(ValidationError):
        DocumentStatementLinesCitationTarget.model_validate(
            {"kind": "lines", "regions": [_region(index) for index in range(65)]}
        )


@pytest.mark.parametrize("oversized_field", ["pageIndices", "regions"])
def test_statement_pdf_citation_target_rejects_more_than_64_geometry_entries(
    oversized_field: str,
) -> None:
    payload: dict[str, object] = {
        "kind": "pdf",
        "pageIndices": [],
        "regions": [],
    }
    payload[oversized_field] = (
        list(range(65))
        if oversized_field == "pageIndices"
        else [_region(index) for index in range(65)]
    )

    with pytest.raises(ValidationError):
        DocumentStatementPdfCitationTarget.model_validate(payload)


def test_document_chat_anchor_create_rejects_empty_pages_wrapper_invariant() -> None:
    with pytest.raises(ValidationError):
        DocumentChatAnchorCreate.model_validate(_valid_anchor_body(pages=[]))


def test_document_chat_anchor_page_create_accepts_valid_page_payload() -> None:
    page = DocumentChatAnchorPageCreate.model_validate(
        {"page_index": 0, "rects": [{"x0": 0, "y0": 0.5, "x1": 10, "y1": 5.5}]}
    )

    assert page.page_index == 0
    assert page.rects == [StrictSelectionRect(x0=0, y0=0.5, x1=10, y1=5.5)]


@pytest.mark.parametrize("page_index", [-1, "0", 0.0, True])
def test_document_chat_anchor_page_create_rejects_invalid_page_indexes(
    page_index: object,
) -> None:
    with pytest.raises(ValidationError):
        DocumentChatAnchorPageCreate.model_validate(
            {
                "page_index": page_index,
                "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}],
            }
        )


def test_document_chat_anchor_page_create_rejects_empty_rects() -> None:
    with pytest.raises(ValidationError):
        DocumentChatAnchorPageCreate.model_validate({"page_index": 0, "rects": []})


def test_strict_selection_rect_accepts_valid_int_and_float_geometry() -> None:
    rect = StrictSelectionRect.model_validate({"x0": 0, "y0": 0.5, "x1": 10, "y1": 5.5})

    assert rect == StrictSelectionRect(x0=0, y0=0.5, x1=10, y1=5.5)


@pytest.mark.parametrize(
    "rect",
    [
        {"x0": "0", "y0": 0, "x1": 10, "y1": 5},
        {"x0": True, "y0": 0, "x1": 10, "y1": 5},
        {"x0": float("nan"), "y0": 0, "x1": 10, "y1": 5},
        {"x0": float("inf"), "y0": 0, "x1": 10, "y1": 5},
        {"x0": 1, "y0": 0, "x1": 1, "y1": 5},
        {"x0": 0, "y0": 5, "x1": 10, "y1": 5},
        {"x0": 10, "y0": 5, "x1": 0, "y1": 1},
    ],
)
def test_strict_selection_rect_rejects_invalid_geometry(
    rect: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        StrictSelectionRect.model_validate(rect)


@pytest.mark.parametrize(
    "source_offsets",
    [
        {"start": None, "end": None},
        {"start": 10, "end": 20},
    ],
)
def test_selection_offset_range_accepts_valid_ranges(
    source_offsets: dict[str, object],
) -> None:
    offset_range = SelectionOffsetRange.model_validate(source_offsets)

    assert offset_range.start == source_offsets["start"]
    assert offset_range.end == source_offsets["end"]


@pytest.mark.parametrize(
    "source_offsets",
    [
        {"start": "10", "end": 20},
        {"start": True, "end": 20},
        {"start": -1, "end": 20},
        {"start": 20, "end": 10},
        {"start": 10, "end": 10},
        {"start": 10, "end": None},
        {"start": None, "end": 20},
        {"start": 10, "end": 20, "extra": 30},
    ],
)
def test_selection_offset_range_rejects_invalid_ranges(
    source_offsets: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        SelectionOffsetRange.model_validate(source_offsets)


@pytest.mark.parametrize("sentence_index", [0, 2])
def test_sentence_index_accepts_valid_non_negative_strict_ints(
    sentence_index: int,
) -> None:
    assert SENTENCE_INDEX_ADAPTER.validate_python(sentence_index) == sentence_index


@pytest.mark.parametrize("sentence_index", ["1", True, 1.0, -1])
def test_sentence_index_rejects_invalid_values(sentence_index: object) -> None:
    with pytest.raises(ValidationError):
        SENTENCE_INDEX_ADAPTER.validate_python(sentence_index)
