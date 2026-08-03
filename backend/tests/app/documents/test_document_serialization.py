from __future__ import annotations

import json
from uuid import uuid4

import pytest

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.repositories.chat_anchors import (
    ChatAnchorOverlayRow,
    ThreadSelectionHighlightRow,
)
from app.documents.serialization.documents import (
    serialize_chat_anchor_overlay,
    serialize_thread_selection_highlight,
)
from app.selection.geometry import StrictSelectionRect


def _overlay_row(pages_json: object) -> ChatAnchorOverlayRow:
    return ChatAnchorOverlayRow(
        id=uuid4(),
        thread_id=uuid4(),
        preview="Stable anchor",
        pages_json=pages_json,
    )


def test_stable_overlay_reuses_the_once_hydrated_canonical_rectangle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    anchor = _overlay_row(
        [
            {
                "page_index": 4,
                "rects": [{"x0": 0.125, "y0": 2.25, "x1": 3.5, "y1": 9.75}],
            }
        ]
    )

    def reject_second_validation(cls, value, **kwargs):
        del cls, value, kwargs
        raise AssertionError("stable overlay rectangle was validated twice")

    monkeypatch.setattr(
        StrictSelectionRect,
        "model_validate",
        classmethod(reject_second_validation),
    )

    overlay = serialize_chat_anchor_overlay(
        anchor,
        document_id=uuid4(),
        page_start=4,
        page_end=4,
    )

    assert overlay is not None
    assert overlay.pages[0].rect.model_dump() == {
        "x0": 0.125,
        "y0": 2.25,
        "x1": 3.5,
        "y1": 9.75,
    }


@pytest.mark.parametrize(
    "pages_json",
    [
        [
            {
                "page_index": 0,
                "rects": [
                    {"x0": 1, "y0": 2, "x1": 3, "y1": 4},
                    {"x0": 5, "y0": 6, "x1": 7, "y1": 8},
                ],
            }
        ],
        [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            },
            {
                "page_index": 1,
                "rects": [{"x0": 5, "y0": 6, "x1": 7, "y1": 8}],
            },
        ],
    ],
)
def test_stable_overlay_requires_exactly_one_page_and_rectangle(
    pages_json: object,
) -> None:
    document_id = uuid4()
    anchor = _overlay_row(pages_json)

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        serialize_chat_anchor_overlay(
            anchor,
            document_id=document_id,
            page_start=0,
            page_end=1,
        )

    message = str(exc_info.value)
    assert f"document_id={document_id}" in message
    assert f"anchor_id={anchor.id}" in message
    assert "exactly one page and one rectangle" in message


def test_stable_overlay_reports_malformed_present_rectangle_context() -> None:
    document_id = uuid4()
    anchor = _overlay_row(
        [
            {
                "page_index": 0,
                "rects": [{"x0": 3, "y0": 2, "x1": 3, "y1": 4}],
            }
        ]
    )

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        serialize_chat_anchor_overlay(
            anchor,
            document_id=document_id,
            page_start=0,
            page_end=0,
        )

    message = str(exc_info.value)
    assert f"document_id={document_id}" in message
    assert f"anchor_id={anchor.id}" in message
    assert "pages_json[0].rects[0]" in message
    assert "positive non-reversed area" in message


def test_stable_overlay_rejects_unexpected_persisted_rectangle_fields() -> None:
    document_id = uuid4()
    anchor = _overlay_row(
        [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4, "rotation": 0}],
            }
        ]
    )

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        serialize_chat_anchor_overlay(
            anchor,
            document_id=document_id,
            page_start=0,
            page_end=0,
        )

    message = str(exc_info.value)
    assert f"document_id={document_id}" in message
    assert f"anchor_id={anchor.id}" in message
    assert "pages_json[0].rects[0]" in message
    assert "unexpected persisted rectangle fields: rotation" in message


@pytest.mark.parametrize("sqlite_scalar", [False, True])
def test_selection_highlight_hydrates_postgres_mapping_or_sqlite_json_string(
    sqlite_scalar: bool,
) -> None:
    raw_rect = {"x0": 1.125, "y0": 2.25, "x1": 3.5, "y1": 4.75}
    row = ThreadSelectionHighlightRow(
        anchor_id=uuid4(),
        page_position=0,
        rect_position=0,
        page_index=6,
        rect_json=json.dumps(raw_rect) if sqlite_scalar else raw_rect,
    )

    highlight = serialize_thread_selection_highlight(row, document_id=uuid4())

    assert highlight.page_index == 6
    assert highlight.rect.model_dump() == raw_rect


@pytest.mark.parametrize(
    "rect_json",
    [
        {"x0": "1", "y0": 2, "x1": 3, "y1": 4},
        '{"x0": 1, "y0": 2, "x1": 1, "y1": 4}',
    ],
)
def test_selection_highlight_reports_malformed_present_rectangle_context(
    rect_json: object,
) -> None:
    document_id = uuid4()
    row = ThreadSelectionHighlightRow(
        anchor_id=uuid4(),
        page_position=0,
        rect_position=0,
        page_index=0,
        rect_json=rect_json,
    )

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        serialize_thread_selection_highlight(row, document_id=document_id)

    message = str(exc_info.value)
    assert f"document_id={document_id}" in message
    assert f"anchor_id={row.anchor_id}" in message
    assert "rect" in message


def test_selection_highlight_rejects_unexpected_persisted_rectangle_fields() -> None:
    document_id = uuid4()
    row = ThreadSelectionHighlightRow(
        anchor_id=uuid4(),
        page_position=0,
        rect_position=0,
        page_index=0,
        rect_json={"x0": 1, "y0": 2, "x1": 3, "y1": 4, "rotation": 0},
    )

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        serialize_thread_selection_highlight(row, document_id=document_id)

    message = str(exc_info.value)
    assert f"document_id={document_id}" in message
    assert f"anchor_id={row.anchor_id}" in message
    assert "rect" in message
    assert "unexpected persisted rectangle fields: rotation" in message
