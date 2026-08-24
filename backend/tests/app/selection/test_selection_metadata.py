from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from app.chat import schemas as chat_schemas
from app.chat.context.selection_types import (
    ChatSelectionDecodeError,
    compact_chat_selections_from_storage,
    compact_chat_selections_to_storage,
)
from tests.app.chat_selection_helpers import admitted_chat_selection


def _valid_pages() -> list[dict[str, object]]:
    return [
        {
            "page_index": 0,
            "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
        }
    ]


def test_active_selection_request_builds_frozen_compact_value() -> None:
    document_id = uuid4()
    request = chat_schemas.ActiveSelectionRequest.model_validate(
        {
            "document_id": str(document_id).upper(),
            "text": "  selected text\n",
            "pages": _valid_pages(),
        }
    )

    selection = admitted_chat_selection(request)

    assert selection.document_id == document_id
    assert isinstance(selection.document_id, UUID)
    assert selection.text == "  selected text\n"
    assert not hasattr(selection, "source_offsets")
    assert not hasattr(selection, "sentence_indices")
    with pytest.raises(ValidationError, match="frozen"):
        selection.text = "mutated"  # type: ignore[misc]


def test_compact_storage_round_trip_has_one_exact_shape() -> None:
    selection = admitted_chat_selection(
        {
            "document_id": str(uuid4()),
            "document_title": "Document title",
            "text": "selected text",
            "pages": _valid_pages(),
        }
    )

    stored = compact_chat_selections_to_storage((selection,))

    assert set(stored[0]) == {
        "document_id",
        "document_title",
        "selected_text",
        "pages",
    }
    assert (
        compact_chat_selections_to_storage(
            compact_chat_selections_from_storage(stored, require_non_empty=True)
        )
        == stored
    )
    with pytest.raises(ChatSelectionDecodeError):
        compact_chat_selections_from_storage(
            [stored[0] | {"source_offsets": {"start": 1, "end": 2}}]
        )
