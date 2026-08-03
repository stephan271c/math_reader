"""Mechanical SQL helpers for chat persistence assertions in tests."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import undefer

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage


async def list_persisted_chat_messages(
    session: AsyncSession,
    thread_id: UUID,
    *,
    include_turn_context: bool = False,
) -> list[ChatMessage]:
    """Inspect persisted rows in the display order owned by their writer."""

    statement = select(ChatMessage).where(ChatMessage.thread_id == thread_id)
    if include_turn_context:
        statement = statement.options(undefer(ChatMessage.turn_context_json))
    rows = await session.scalars(
        statement.order_by(ChatMessage.canonical_index.asc(), ChatMessage.id.asc())
    )
    return list(rows.all())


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
    turn_context_json: dict[str, Any] | None = None,
) -> ChatMessage:
    """Stage a raw legacy/synthetic row without expanding production writers."""

    now = datetime.now(UTC)
    message = ChatMessage(
        id=message_id,
        thread_id=thread_id,
        role=role,
        content=content,
        canonical_index=canonical_index,
        metadata_json=metadata_json,
        turn_context_json=turn_context_json,
        turn_id=turn_id,
        created_at=now,
        updated_at=now,
    )
    session.add(message)
    return message


__all__ = ["list_persisted_chat_messages", "stage_synthetic_chat_message"]
