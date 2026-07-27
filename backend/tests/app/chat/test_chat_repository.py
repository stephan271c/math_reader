from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.turn_context_snapshot import (
    TurnContextSnapshotDecodeError,
    TurnContextSnapshotV1,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatMessagesMissingError, ChatRepository
from tests.app.factories import AppTestFactory


def _empty_snapshot() -> TurnContextSnapshotV1:
    return TurnContextSnapshotV1(
        frozen_model_context="",
        selections=(),
        project_documents_added=(),
        project_documents_changed=(),
        mentioned_statements=None,
        emitted_reading_position=None,
        last_announced_reading_position=None,
    )


async def test_repository_persists_only_visible_messages_with_human_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id = uuid4()
    turn_id = uuid4()
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="question",
            message_id=human_id,
            turn_context=_empty_snapshot(),
            turn_id=turn_id,
        )
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="answer",
            turn_id=turn_id,
        )
        await session.commit()

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(
            thread_id,
            include_turn_context=True,
        )

    assert [(message.role, message.content) for message in messages] == [
        (ChatMessageRole.human, "question"),
        (ChatMessageRole.ai, "answer"),
    ]
    assert messages[0].turn_context_json == _empty_snapshot().to_metadata()
    assert not hasattr(ChatMessage, "is_generated_context")
    assert not hasattr(ChatMessage, "context_event")
    assert not hasattr(ChatMessage, "context_human_message_id")


async def test_repository_snapshot_projection_fails_clearly_when_missing(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id = uuid4()
    turn_id = uuid4()
    async with session_factory() as session:
        await ChatRepository(session).create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="legacy invariant violation",
            message_id=human_id,
            turn_id=turn_id,
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(TurnContextSnapshotDecodeError, match="no turn context"):
            await ChatRepository(session).get_human_turn_context_for_regeneration(
                thread_id=thread_id,
                human_message_id=human_id,
                turn_id=turn_id,
            )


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


def test_empty_snapshot_has_no_live_workspace_fallback() -> None:
    snapshot = _empty_snapshot()
    assert snapshot.last_announced_reading_position is None
    assert snapshot.emitted_reading_position is None
    assert CurrentPdfContext().is_empty()
