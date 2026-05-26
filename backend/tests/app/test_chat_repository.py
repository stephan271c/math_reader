from __future__ import annotations

from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.generated_context import GeneratedContextMessageDraft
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


async def test_create_message_persists_generated_context_columns(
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
        message = await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.context,
            content="<active_selection>selected text</active_selection>",
            metadata_json={
                "generated_context": True,
                "context_event": "active_selection",
                "human_message_id": str(human_id),
            },
        )
        await session.commit()

    assert message.is_generated_context is True
    assert message.context_event == "active_selection"
    assert UUID(str(message.context_human_message_id)) == human_id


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
        message = await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.context,
            content="<active_selection>selected text</active_selection>",
            metadata_json={
                "generated_context": True,
                "context_event": "active_selection",
                "human_message_id": str(human_id),
            },
        )

        updated = await repository.update_message(
            message,
            content="plain context",
            metadata_json={"note": "manual context"},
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
            context_messages=[
                GeneratedContextMessageDraft(
                    event="active_selection",
                    content="<active_selection>selected text</active_selection>",
                    metadata_json={
                        "generated_context": True,
                        "context_event": "active_selection",
                        "human_message_id": str(human_id),
                    },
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
