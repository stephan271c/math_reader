from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from app.chat import schemas as chat_schemas
from app.chat.context.selection_types import (
    ChatSelectionDecodeError,
    chat_selections_from_storage_v1,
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


def test_historical_migration_decoder_validates_then_discards_wide_fields() -> None:
    [selection] = chat_selections_from_storage_v1(
        [
            {
                "document_id": str(uuid4()),
                "document_title": "Historical title",
                "text": "selected text",
                "raw_pdf_text": "old duplicate",
                "pages": _valid_pages(),
                "source_offsets": {"start": 10, "end": 30},
                "sentence_indices": [0, 2],
                "statements": [
                    {
                        "statement_index": 4,
                        "name": "Theorem 2",
                        "coverage": 0.75,
                        "markdown_location": {
                            "start_line": 5,
                            "end_line": 7,
                            "start_offset": 20,
                            "end_offset": 40,
                        },
                    }
                ],
                "selection_expansion": {
                    "original_offsets": {"start": 10, "end": 30},
                    "expanded_offsets": {"start": 5, "end": 40},
                    "threshold": 0.5,
                    "expanded_statement_indices": [4],
                },
            }
        ],
        require_non_empty=True,
    )

    assert selection.text == "selected text"
    assert not hasattr(selection, "raw_pdf_text")
    assert not hasattr(selection, "statements")


@pytest.mark.parametrize(
    ("corruption", "expected_path"),
    [
        ("negative_page", ("selections", 0, "pages", 0, "page_index")),
        ("inverted_offsets", ("selections", 0, "source_offsets")),
        ("inverted_rectangle", ("selections", 0, "pages", 0, "rects", 0)),
        (
            "overflowed_coordinate",
            ("selections", 0, "pages", 0, "rects", 0, "x1"),
        ),
        (
            "overflowed_width",
            ("selections", 0, "pages", 0, "rects", 0),
        ),
        (
            "nonfinite_threshold",
            ("selections", 0, "selection_expansion", "threshold"),
        ),
        ("negative_sentence_index", ("selections", 0, "sentence_indices", 0)),
    ],
)
def test_historical_migration_decoder_rejects_semantic_corruption(
    corruption: str,
    expected_path: tuple[str | int, ...],
) -> None:
    metadata: dict[str, object] = {
        "document_id": str(uuid4()),
        "text": "selected",
        "pages": _valid_pages(),
        "source_offsets": {"start": 1, "end": 2},
        "sentence_indices": [0],
        "selection_expansion": {
            "original_offsets": {"start": 1, "end": 2},
            "expanded_offsets": {"start": 1, "end": 3},
            "threshold": 0.5,
            "expanded_statement_indices": [0],
        },
    }
    if corruption == "negative_page":
        metadata["pages"][0]["page_index"] = -1  # type: ignore[index]
    elif corruption == "inverted_offsets":
        metadata["source_offsets"] = {"start": 3, "end": 2}
    elif corruption == "inverted_rectangle":
        metadata["pages"][0]["rects"][0]["x1"] = 0  # type: ignore[index]
    elif corruption == "overflowed_coordinate":
        metadata["pages"][0]["rects"][0]["x1"] = 10**400  # type: ignore[index]
    elif corruption == "overflowed_width":
        metadata["pages"][0]["rects"][0]["x0"] = -1e308  # type: ignore[index]
        metadata["pages"][0]["rects"][0]["x1"] = 1e308  # type: ignore[index]
    elif corruption == "nonfinite_threshold":
        metadata["selection_expansion"]["threshold"] = float("nan")  # type: ignore[index]
    elif corruption == "negative_sentence_index":
        metadata["sentence_indices"] = [-1]

    with pytest.raises(ChatSelectionDecodeError) as exc_info:
        chat_selections_from_storage_v1([metadata], require_non_empty=True)

    assert exc_info.value.path == expected_path
