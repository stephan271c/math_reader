from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.chat.models import ChatMessage, ChatThread
from app.chat.enums import ChatMessageRole
from app.chat.agent.generated_context import (
    CONTEXT_EVENT_ORDER,
    GeneratedContextMessageDraft,
    context_event,
    current_pdf_page_from_context_message,
    sort_chat_messages_with_context,
)
from app.chat.agent.types import CurrentPdfPageContext

VISIBLE_CHAT_ROLES = (ChatMessageRole.human, ChatMessageRole.ai)
# Chat ordering is intentionally timestamp-based for this local single-user app.
# Random UUIDs are not causal tie-breakers; a per-thread message_index would be
# the stricter model if multi-writer ordering matters.


@dataclass(frozen=True, slots=True)
class ChatThreadPreview:
    thread: ChatThread
    preview: str


class ChatRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_thread(
        self,
        *,
        project_id: UUID,
        title: str,
    ) -> ChatThread:
        thread = ChatThread(
            project_id=project_id,
            title=_normalize_thread_title(title),
        )
        self.session.add(thread)
        await self.session.flush()
        await self.session.refresh(thread)
        return thread

    async def list_project_threads(self, project_id: UUID) -> list[ChatThread]:
        result = await self.session.scalars(
            select(ChatThread)
            .options(selectinload(ChatThread.messages))
            .where(ChatThread.project_id == project_id)
            .order_by(ChatThread.updated_at.desc())
        )
        return list(result.all())

    async def list_project_thread_previews(
        self, project_id: UUID
    ) -> list[ChatThreadPreview]:
        result = await self.session.scalars(
            select(ChatThread)
            .where(ChatThread.project_id == project_id)
            .order_by(ChatThread.updated_at.desc())
        )
        threads = list(result.all())
        return [
            ChatThreadPreview(
                thread=thread,
                preview=thread.title,
            )
            for thread in threads
        ]

    async def get_thread(self, thread_id: UUID) -> ChatThread | None:
        result = await self.session.scalar(
            select(ChatThread)
            .options(selectinload(ChatThread.messages))
            .where(ChatThread.id == thread_id)
        )
        return result

    async def get_thread_basic(self, thread_id: UUID) -> ChatThread | None:
        return await self.session.get(ChatThread, thread_id)

    async def resolve_thread_preview(self, thread: ChatThread) -> str:
        return thread.title

    async def update_thread(
        self,
        thread: ChatThread,
        *,
        title: str,
    ) -> ChatThread:
        thread.title = _normalize_thread_title(title)
        await self.session.flush()
        await self.session.refresh(thread)
        return thread

    async def delete_thread(self, thread: ChatThread) -> None:
        await self.session.delete(thread)
        await self.session.flush()

    async def list_messages(self, thread_id: UUID) -> list[ChatMessage]:
        result = await self.session.scalars(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .order_by(ChatMessage.created_at.asc())
        )
        return sort_chat_messages_with_context(list(result.all()))

    async def get_message(
        self, thread_id: UUID, message_id: UUID
    ) -> ChatMessage | None:
        return await self.session.scalar(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.id == message_id)
        )

    async def get_message_by_role(
        self,
        *,
        thread_id: UUID,
        message_id: UUID,
        role: ChatMessageRole,
    ) -> ChatMessage | None:
        return await self.session.scalar(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.id == message_id)
            .where(ChatMessage.role == role)
        )

    async def get_latest_visible_message(self, thread_id: UUID) -> ChatMessage | None:
        return await self.session.scalar(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.role.in_(VISIBLE_CHAT_ROLES))
            .order_by(ChatMessage.created_at.desc())
            .limit(1)
        )

    async def get_latest_human_message(self, thread_id: UUID) -> ChatMessage | None:
        return await self.session.scalar(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.role == ChatMessageRole.human)
            .order_by(ChatMessage.created_at.desc())
            .limit(1)
        )

    async def get_human_message_before(
        self,
        *,
        thread_id: UUID,
        message: ChatMessage,
    ) -> ChatMessage | None:
        turn_id = getattr(message, "turn_id", None)
        if turn_id is not None:
            same_turn_human = await self.session.scalar(
                select(ChatMessage)
                .where(ChatMessage.thread_id == thread_id)
                .where(ChatMessage.role == ChatMessageRole.human)
                .where(ChatMessage.turn_id == turn_id)
                .where(ChatMessage.id != message.id)
                .limit(1)
            )
            if same_turn_human is not None:
                return same_turn_human
        return await self.session.scalar(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.role == ChatMessageRole.human)
            .where(ChatMessage.created_at < message.created_at)
            .order_by(ChatMessage.created_at.desc())
            .limit(1)
        )

    async def get_visible_message_before(
        self,
        *,
        thread_id: UUID,
        message: ChatMessage,
    ) -> ChatMessage | None:
        return await self.session.scalar(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.role.in_(VISIBLE_CHAT_ROLES))
            .where(ChatMessage.created_at < message.created_at)
            .order_by(ChatMessage.created_at.desc())
            .limit(1)
        )

    async def list_visible_messages_after(
        self,
        *,
        thread_id: UUID,
        message: ChatMessage,
    ) -> list[ChatMessage]:
        result = await self.session.scalars(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.role.in_(VISIBLE_CHAT_ROLES))
            .where(_visible_after_message_filter(message))
            .order_by(ChatMessage.created_at.asc())
        )
        return list(result.all())

    async def list_visible_tail_message_ids(
        self,
        *,
        thread_id: UUID,
        limit: int,
    ) -> tuple[UUID, ...]:
        if limit <= 0:
            return ()
        result = await self.session.scalars(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.role.in_(VISIBLE_CHAT_ROLES))
            .order_by(ChatMessage.created_at.desc())
            .limit(limit)
        )
        messages = list(result.all())
        messages.reverse()
        return tuple(UUID(str(message.id)) for message in messages)

    async def list_messages_by_ids(
        self,
        *,
        thread_id: UUID,
        message_ids: Sequence[UUID],
    ) -> list[ChatMessage]:
        if not message_ids:
            return []
        result = await self.session.scalars(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.id.in_(message_ids))
        )
        messages_by_id = {UUID(str(message.id)): message for message in result.all()}
        return [
            messages_by_id[message_id]
            for message_id in message_ids
            if message_id in messages_by_id
        ]

    async def list_generated_context_messages_for_human(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
    ) -> list[ChatMessage]:
        result = await self.session.scalars(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.role == ChatMessageRole.context)
            .where(ChatMessage.is_generated_context.is_(True))
            .where(ChatMessage.context_human_message_id == human_message_id)
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        )
        return sorted(result.all(), key=_context_message_sort_key)

    async def get_latest_reading_position_context_page(
        self,
        thread_id: UUID,
    ) -> CurrentPdfPageContext | None:
        result = await self.session.scalars(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.role == ChatMessageRole.context)
            .where(ChatMessage.is_generated_context.is_(True))
            .where(ChatMessage.context_event == "reading_position")
            .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
        )
        for message in result.all():
            page = current_pdf_page_from_context_message(message)
            if page is not None:
                return page
        return None

    async def list_prior_generated_document_context_messages(
        self,
        *,
        thread_id: UUID,
        exclude_human_id: UUID,
    ) -> list[ChatMessage]:
        result = await self.session.scalars(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.role == ChatMessageRole.context)
            .where(ChatMessage.is_generated_context.is_(True))
            .where(
                ChatMessage.context_event.in_(
                    ("project_document_added", "project_document_changed")
                )
            )
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        )
        messages: list[ChatMessage] = []
        for message in result.all():
            if message.context_human_message_id == exclude_human_id:
                continue
            messages.append(message)
        return messages

    async def create_message(
        self,
        *,
        thread_id: UUID,
        role: ChatMessageRole,
        content: str,
        message_id: UUID | None = None,
        metadata_json: dict[str, Any] | None = None,
        turn_id: UUID | None = None,
    ) -> ChatMessage:
        now = datetime.now(UTC)
        context_fields = _generated_context_fields(metadata_json)
        if message_id is not None:
            message = ChatMessage(
                id=message_id,
                thread_id=thread_id,
                role=role,
                content=content,
                metadata_json=metadata_json,
                turn_id=turn_id,
                **context_fields,
                created_at=now,
                updated_at=now,
            )
        else:
            message = ChatMessage(
                thread_id=thread_id,
                role=role,
                content=content,
                metadata_json=metadata_json,
                turn_id=turn_id,
                **context_fields,
                created_at=now,
                updated_at=now,
            )
        self.session.add(message)
        await self.session.execute(
            update(ChatThread)
            .where(ChatThread.id == thread_id)
            .values(updated_at=func.now())
        )
        await self.session.flush()
        await self.session.refresh(message)
        return message

    async def update_message(
        self,
        message: ChatMessage,
        *,
        content: str,
        metadata_json: dict[str, Any] | None,
        turn_id: UUID | None = None,
    ) -> ChatMessage:
        message.content = content
        message.metadata_json = metadata_json
        for field_name, field_value in _generated_context_fields(metadata_json).items():
            setattr(message, field_name, field_value)
        if turn_id is not None:
            message.turn_id = turn_id
        await self._touch_thread(UUID(str(message.thread_id)))
        await self.session.flush()
        await self.session.refresh(message)
        return message

    async def assign_message_turn_id(
        self,
        message: ChatMessage,
        *,
        turn_id: UUID,
    ) -> ChatMessage:
        message.turn_id = turn_id
        await self._touch_thread(UUID(str(message.thread_id)))
        await self.session.flush()
        await self.session.refresh(message)
        return message

    async def delete_messages(self, messages: Sequence[ChatMessage]) -> None:
        thread_ids = {UUID(str(message.thread_id)) for message in messages}
        for message in messages:
            await self.session.delete(message)
        for thread_id in thread_ids:
            await self._touch_thread(thread_id)
        await self.session.flush()

    async def replace_context_messages_for_human(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
        context_messages: Sequence[GeneratedContextMessageDraft],
    ) -> None:
        result = await self.session.execute(
            delete(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.role == ChatMessageRole.context)
            .where(ChatMessage.is_generated_context.is_(True))
            .where(ChatMessage.context_human_message_id == human_message_id)
            .execution_options(synchronize_session=False)
        )
        deleted_count = result.rowcount or 0
        for context_message in context_messages:
            now = datetime.now(UTC)
            self.session.add(
                ChatMessage(
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content=context_message.content,
                    metadata_json=context_message.metadata_json,
                    turn_id=turn_id,
                    **_generated_context_fields(context_message.metadata_json),
                    created_at=now,
                    updated_at=now,
                )
            )
        if deleted_count or context_messages:
            await self._touch_thread(thread_id)
        await self.session.flush()

    async def _touch_thread(self, thread_id: UUID) -> None:
        await self.session.execute(
            update(ChatThread)
            .where(ChatThread.id == thread_id)
            .values(updated_at=func.now())
        )


def _context_message_sort_key(message: ChatMessage) -> tuple[int, str]:
    event = context_event(message)
    return (CONTEXT_EVENT_ORDER.get(event or "", 100), str(message.id))


def _generated_context_fields(
    metadata_json: dict[str, Any] | None,
) -> dict[str, object | None]:
    if (
        not isinstance(metadata_json, dict)
        or metadata_json.get("generated_context") is not True
    ):
        return {
            "is_generated_context": False,
            "context_event": None,
            "context_human_message_id": None,
        }

    event = metadata_json.get("context_event")
    human_message_id = metadata_json.get("human_message_id")
    parsed_human_message_id: UUID | None = None
    if isinstance(human_message_id, str):
        try:
            parsed_human_message_id = UUID(human_message_id)
        except ValueError:
            parsed_human_message_id = None
    return {
        "is_generated_context": True,
        "context_event": event if isinstance(event, str) else None,
        "context_human_message_id": parsed_human_message_id,
    }


def _visible_after_message_filter(message: ChatMessage) -> object:
    turn_id = getattr(message, "turn_id", None)
    if turn_id is None:
        return ChatMessage.created_at > message.created_at
    return or_(
        ChatMessage.created_at > message.created_at,
        (ChatMessage.turn_id == turn_id) & (ChatMessage.id != message.id),
    )


def _normalize_thread_title(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Chat thread title must be a string.")
    title = " ".join(text.strip().split())
    if not title:
        raise ValueError("Chat thread title must not be blank.")
    if len(title) > 255:
        raise ValueError("Chat thread title must be 255 characters or fewer.")
    return title
