from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.assistant_metadata import (
    AssistantTextPart,
    assistant_message_metadata,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatMessagesMissingError, ChatRepository
from tests.app.chat_message_test_support import list_persisted_chat_messages
from tests.app.factories import AppTestFactory


async def test_repository_persists_only_current_visible_message_contracts(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id = uuid4()
    assistant_id = uuid4()
    turn_id = uuid4()
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_human_message(
            thread_id=thread_id,
            content="question",
            message_id=human_id,
            turn_id=turn_id,
        )
        await repository.create_assistant_message(
            thread_id=thread_id,
            message_id=assistant_id,
            turn_id=turn_id,
            metadata_json=assistant_message_metadata(
                ui_parts=(AssistantTextPart(type="text", text="answer", state="done"),),
                citation_context=None,
                checkpoint_id="checkpoint-1",
            ),
        )
        await session.commit()

    async with session_factory() as session:
        history = await ChatRepository(session).read_canonical_history(thread_id)
        messages = await list_persisted_chat_messages(session, thread_id)

    assert history is not None
    assert [message.id for message in messages] == [human_id, assistant_id]
    assert [message.turn_id for message in messages] == [turn_id, turn_id]
    assert messages[0].metadata_json is None
    assert messages[1].metadata_json == {
        "ui_parts": [{"type": "text", "text": "answer", "state": "done"}],
        "checkpoint_id": "checkpoint-1",
    }
    assert "turn_context_json" not in ChatMessage.__table__.c


async def test_canonical_revision_advances_and_rolls_back_with_transcript(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_human_message(
            thread_id=thread_id,
            message_id=uuid4(),
            content="rolled back",
            turn_id=uuid4(),
        )
        await repository.advance_canonical_revision(thread_id)
        await session.rollback()

    async with session_factory() as session:
        repository = ChatRepository(session)
        history = await repository.read_canonical_history(thread_id)
        assert history is not None
        assert history.canonical_revision == 0
        assert history.messages == ()
        await repository.create_human_message(
            thread_id=thread_id,
            message_id=uuid4(),
            content="committed",
            turn_id=uuid4(),
        )
        await repository.advance_canonical_revision(thread_id)
        await session.commit()

    async with session_factory() as session:
        history = await ChatRepository(session).read_canonical_history(thread_id)
    assert history is not None
    assert history.canonical_revision == 1
    assert [message.content for message in history.messages] == ["committed"]


async def test_list_messages_by_ids_preserves_requested_order_and_scope(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    first_id, second_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    async with session_factory() as session:
        repository = ChatRepository(session)
        messages = await repository.list_messages_by_ids(
            thread_id=thread_id,
            message_ids=(second_id, first_id),
        )
        with pytest.raises(ChatMessagesMissingError):
            await repository.list_messages_by_ids(
                thread_id=thread_id,
                message_ids=(uuid4(),),
            )

    assert [message.id for message in messages] == [second_id, first_id]
