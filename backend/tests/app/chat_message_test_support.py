"""Mechanical SQL helpers for chat persistence assertions in tests."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.assistant_metadata import AssistantTextPart
from app.chat.enums import ChatMessageRole
from app.chat.message_parts import (
    MessagePartsDocumentV1,
    StoredTextPart,
    assistant_message_parts,
    human_message_parts,
    message_parts_from_storage,
    message_parts_to_storage,
)
from app.chat.models import ChatMessage
from app.chat.search_projection import project_chat_message_search


async def list_persisted_chat_messages(
    session: AsyncSession,
    thread_id: UUID,
    *,
    include_turn_context: bool = False,
) -> list[ChatMessage]:
    """Inspect persisted rows in the display order owned by their writer."""

    statement = select(ChatMessage).where(ChatMessage.thread_id == thread_id)
    del include_turn_context
    rows = await session.scalars(
        statement.order_by(ChatMessage.canonical_index.asc(), ChatMessage.id.asc())
    )
    return list(rows.all())


def decoded_chat_message_parts(message: ChatMessage) -> MessagePartsDocumentV1:
    """Decode the application-owned transcript stored on one test row."""

    return message_parts_from_storage(message.parts_json, message_id=message.id)


def chat_message_text_parts(message: ChatMessage) -> tuple[str, ...]:
    """Project only stored text parts without inventing a scalar transcript."""

    return tuple(
        part.text
        for part in decoded_chat_message_parts(message).parts
        if isinstance(part, StoredTextPart)
    )


def synthetic_chat_message_storage_fields(
    *,
    message_id: UUID,
    role: ChatMessageRole,
    content: str,
) -> dict[str, object]:
    """Build canonical transcript and projection fields for a synthetic row."""

    if role == ChatMessageRole.human:
        parts = human_message_parts(message_id=message_id, text=content)
    elif role == ChatMessageRole.ai:
        parts = assistant_message_parts(
            message_id=message_id,
            ui_parts=(AssistantTextPart(type="text", text=content, state="done"),),
        )
    else:
        raise ValueError(f"Unsupported synthetic chat message role: {role!r}")
    return {
        "parts_json": message_parts_to_storage(parts),
        "search_text": project_chat_message_search(parts).search_text,
    }


def stage_synthetic_chat_message(
    session: AsyncSession,
    *,
    message_id: UUID,
    thread_id: UUID,
    role: ChatMessageRole,
    content: str,
    turn_id: UUID | None,
    canonical_index: int = 0,
    metadata_json: dict[str, Any] | None = None,
) -> ChatMessage:
    """Stage a raw synthetic row without expanding production writers."""

    message = ChatMessage(
        id=message_id,
        thread_id=thread_id,
        role=role,
        **synthetic_chat_message_storage_fields(
            message_id=message_id,
            role=role,
            content=content,
        ),
        canonical_index=canonical_index,
        metadata_json=metadata_json,
        turn_id=turn_id,
    )
    session.add(message)
    return message


__all__ = [
    "chat_message_text_parts",
    "decoded_chat_message_parts",
    "list_persisted_chat_messages",
    "stage_synthetic_chat_message",
    "synthetic_chat_message_storage_fields",
]
