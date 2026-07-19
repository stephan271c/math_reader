from __future__ import annotations

from uuid import uuid4

import pytest

import app.db.models  # noqa: F401
from app.chat.context.generated_records import (
    GeneratedContextInvariantError,
    GeneratedContextRecord,
)
from app.chat.context.generated_snapshots import ActiveSelectionsContextSnapshot
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage


def _selection_metadata(document_id: str) -> dict[str, object]:
    return {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2.5, "x1": 3, "y1": 4}],
            }
        ],
        "text": "selected text",
    }


def _generated_context_message(
    *,
    event: str = "active_selections",
    metadata_json: object,
    content: str = "exact stored context",
) -> ChatMessage:
    return ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content=content,
        metadata_json=metadata_json,  # type: ignore[arg-type]
        is_generated_context=True,
        context_event=event,
        context_human_message_id=uuid4(),
    )


def test_persisted_row_hydrates_once_into_snapshot_backed_draft() -> None:
    document_id = str(uuid4())
    message = _generated_context_message(
        metadata_json={"selections": [_selection_metadata(document_id)]},
        content="exact frozen prompt text",
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    assert isinstance(record.snapshot, ActiveSelectionsContextSnapshot)
    draft = GeneratedContextMessageDraft(
        snapshot=record.snapshot,
        content=message.content,
    )
    assert draft.content == "exact frozen prompt text"
    assert draft.event == "active_selections"
    assert draft.metadata_json == {"selections": [_selection_metadata(document_id)]}


def test_undecodable_row_error_includes_message_and_event_identity() -> None:
    message = _generated_context_message(metadata_json={"selections": []})

    with pytest.raises(GeneratedContextInvariantError) as exc_info:
        GeneratedContextRecord.from_message(message)

    message_text = str(exc_info.value)
    assert str(message.id) in message_text
    assert "active_selections" in message_text
    assert "undecodable" in message_text


def test_generated_row_relationship_invariants_remain_checked() -> None:
    wrong_role = _generated_context_message(
        metadata_json={"selections": [_selection_metadata(str(uuid4()))]}
    )
    wrong_role.role = ChatMessageRole.human
    with pytest.raises(GeneratedContextInvariantError, match="context role"):
        GeneratedContextRecord.from_message(wrong_role)

    missing_owner = _generated_context_message(
        metadata_json={"selections": [_selection_metadata(str(uuid4()))]}
    )
    missing_owner.context_human_message_id = None
    with pytest.raises(GeneratedContextInvariantError, match="human message id"):
        GeneratedContextRecord.from_message(missing_owner)

    unknown_event = _generated_context_message(
        event="unknown",
        metadata_json={},
    )
    with pytest.raises(GeneratedContextInvariantError, match="unknown"):
        GeneratedContextRecord.from_message(unknown_event)
