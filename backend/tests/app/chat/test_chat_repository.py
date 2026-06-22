from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.projects.models import Project


async def _seed_thread(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[UUID, UUID]:
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        session.add(project)
        await session.flush()
        thread = await ChatRepository(session).create_thread(
            project_id=UUID(str(project.id)),
            title="Repository test",
        )
        await session.commit()
        return UUID(str(project.id)), UUID(str(thread.id))


async def test_create_message_rejects_generated_context_identity_metadata(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="human",
            message_id=human_id,
        )
        with pytest.raises(ValueError, match="Unknown chat message metadata keys"):
            await repository.create_message(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content="<active_selection>selected text</active_selection>",
                metadata_json={
                    "generated_context": True,  # type: ignore[typeddict-unknown-key]
                    "context_event": "active_selection",
                    "human_message_id": str(human_id),
                },
            )
        await session.commit()


async def test_update_message_clears_generated_context_columns(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="human",
            message_id=human_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=uuid4(),
            generated_context_drafts=[
                GeneratedContextMessageDraft(
                    event="active_selection",
                    content="<active_selection>selected text</active_selection>",
                    metadata_json={"selection": {"text": "selected text"}},
                )
            ],
        )
        message = await session.scalar(
            select(ChatMessage).where(ChatMessage.role == ChatMessageRole.context)
        )
        assert message is not None
        assert message.is_generated_context is True

        updated = await repository.update_message(
            message,
            content="plain context",
            metadata_json={"selection": None},
        )
        await session.commit()

    assert updated.is_generated_context is False
    assert updated.context_event is None
    assert updated.context_human_message_id is None


async def test_replace_context_messages_for_human_persists_generated_context_columns(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="human",
            message_id=human_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=uuid4(),
            generated_context_drafts=[
                GeneratedContextMessageDraft(
                    event="active_selection",
                    content="<active_selection>selected text</active_selection>",
                    metadata_json={"selection": {"text": "selected text"}},
                )
            ],
        )
        message = await session.scalar(
            select(ChatMessage).where(ChatMessage.role == ChatMessageRole.context)
        )
        await session.commit()

    assert message is not None
    assert message.is_generated_context is True
    assert message.context_event == "active_selection"
    assert UUID(str(message.context_human_message_id)) == human_id


async def test_list_generated_context_messages_for_human_ignores_metadata_only_rows(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    async with session_factory() as session:
        session.add_all(
            [
                ChatMessage(
                    id=human_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="human",
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="<active_selection>selected</active_selection>",
                    metadata_json={
                        "generated_context": True,
                        "context_event": "active_selection",
                        "human_message_id": str(human_id),
                    },
                    is_generated_context=False,
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="projected context",
                    metadata_json={"selection": {"text": "selected text"}},
                    is_generated_context=True,
                    context_event="active_selection",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=2),
                    updated_at=base_time + timedelta(seconds=2),
                ),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        messages = await ChatRepository(
            session
        ).list_generated_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
        )

    assert [message.content for message in messages] == ["projected context"]


async def test_replace_context_messages_for_human_deletes_projected_rows_only(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    async with session_factory() as session:
        session.add_all(
            [
                ChatMessage(
                    id=human_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="human",
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="legacy context",
                    metadata_json={
                        "generated_context": True,
                        "context_event": "active_selection",
                        "human_message_id": str(human_id),
                    },
                    is_generated_context=False,
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="old projected context",
                    metadata_json={"selection": {"text": "old selected text"}},
                    is_generated_context=True,
                    context_event="active_selection",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=2),
                    updated_at=base_time + timedelta(seconds=2),
                ),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        await ChatRepository(session).replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=uuid4(),
            generated_context_drafts=[
                GeneratedContextMessageDraft(
                    event="active_selection",
                    content="new context",
                    metadata_json={"selection": {"text": "new selected text"}},
                )
            ],
        )
        await session.commit()

    async with session_factory() as session:
        messages = await ChatRepository(
            session
        ).list_generated_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
        )

    assert [message.content for message in messages] == ["new context"]

    async with session_factory() as session:
        all_context_contents = await session.scalars(
            select(ChatMessage.content)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.role == ChatMessageRole.context)
            .order_by(ChatMessage.created_at.asc())
        )

    assert list(all_context_contents) == ["legacy context", "new context"]
