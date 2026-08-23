from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.checkpoints import CanonicalCheckpointRef as AssistantCheckpointRef
from app.chat.context.assistant_metadata import (
    AssistantMessageMetadata as AssistantMessageMetadataV4,
    assistant_metadata_to_storage,
)
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.turn_context_snapshot import (
    TurnContextSnapshotDecodeError,
    TurnContextSnapshot,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatMessagesMissingError, ChatRepository
from tests.app.chat_message_test_support import (
    list_persisted_chat_messages,
    stage_synthetic_chat_message,
)
from tests.app.factories import AppTestFactory


def _empty_snapshot() -> TurnContextSnapshot:
    return TurnContextSnapshot(
        frozen_model_context="",
        selections=(),
        project_documents_added=(),
        project_documents_changed=(),
        mentioned_statements=None,
        emitted_reading_position=None,
        last_announced_reading_position=None,
    )


def _assistant_metadata(
    *,
    assistant_message_id: UUID,
    turn_id: UUID,
) -> AssistantMessageMetadataV4:
    return AssistantMessageMetadataV4(
        message_schema_version=4,
        canonical_checkpoint=AssistantCheckpointRef(
            checkpoint_id=str(uuid4()),
            turn_id=turn_id,
            producer_assistant_run_id=assistant_message_id,
        ),
    )


async def test_repository_persists_only_visible_messages_with_human_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id = uuid4()
    assistant_id = uuid4()
    turn_id = uuid4()
    assistant_metadata = _assistant_metadata(
        assistant_message_id=assistant_id,
        turn_id=turn_id,
    )
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_human_message(
            thread_id=thread_id,
            content="question",
            message_id=human_id,
            turn_context=_empty_snapshot(),
            turn_id=turn_id,
        )
        await repository.create_assistant_message(
            thread_id=thread_id,
            content="answer",
            message_id=assistant_id,
            turn_id=turn_id,
            metadata_json=assistant_metadata,
        )
        await session.commit()

    async with session_factory() as session:
        history = await ChatRepository(session).read_canonical_history(thread_id)

    assert history is not None
    assert "turn_context_json" not in history.messages[0].__dict__

    async with session_factory() as session:
        messages = await list_persisted_chat_messages(
            session,
            thread_id,
            include_turn_context=True,
        )

    assert [(message.role, message.content) for message in messages] == [
        (ChatMessageRole.human, "question"),
        (ChatMessageRole.ai, "answer"),
    ]
    assert [message.id for message in messages] == [human_id, assistant_id]
    assert [message.turn_id for message in messages] == [turn_id, turn_id]
    assert all(message.created_at == message.updated_at for message in messages)
    assert messages[0].metadata_json is None
    assert messages[1].metadata_json == assistant_metadata_to_storage(
        assistant_metadata
    )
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
        stage_synthetic_chat_message(
            session,
            message_id=human_id,
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="legacy invariant violation",
            turn_id=turn_id,
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(TurnContextSnapshotDecodeError, match="no turn context"):
            await ChatRepository(session).get_human_turn_context_snapshot(
                thread_id=thread_id,
                human_message_id=human_id,
                turn_id=turn_id,
            )


async def test_repository_hydrates_exact_human_turn_context_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    _, foreign_thread_id = await app_factory.create_thread()
    human_id = uuid4()
    assistant_id = uuid4()
    turn_id = uuid4()
    snapshot = _empty_snapshot()
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_human_message(
            thread_id=thread_id,
            content="question",
            message_id=human_id,
            turn_context=snapshot,
            turn_id=turn_id,
        )
        await repository.create_assistant_message(
            thread_id=thread_id,
            content="answer",
            message_id=assistant_id,
            turn_id=turn_id,
            metadata_json=_assistant_metadata(
                assistant_message_id=assistant_id,
                turn_id=turn_id,
            ),
        )
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        assert (
            await repository.get_human_turn_context_snapshot(
                thread_id=thread_id,
                human_message_id=human_id,
                turn_id=turn_id,
            )
            == snapshot
        )
        for requested_thread_id, message_id, requested_turn_id in (
            (thread_id, uuid4(), turn_id),
            (thread_id, assistant_id, turn_id),
            (thread_id, human_id, uuid4()),
            (foreign_thread_id, human_id, turn_id),
        ):
            with pytest.raises(ChatMessagesMissingError):
                await repository.get_human_turn_context_snapshot(
                    thread_id=requested_thread_id,
                    human_message_id=message_id,
                    turn_id=requested_turn_id,
                )


async def test_repository_snapshot_decode_failure_includes_human_identity(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id = uuid4()
    turn_id = uuid4()
    async with session_factory() as session:
        repository = ChatRepository(session)
        message = await repository.create_human_message(
            thread_id=thread_id,
            content="question",
            message_id=human_id,
            turn_context=_empty_snapshot(),
            turn_id=turn_id,
        )
        message.turn_context_json = {"version": 2}
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(TurnContextSnapshotDecodeError) as exc_info:
            await ChatRepository(session).get_human_turn_context_snapshot(
                thread_id=thread_id,
                human_message_id=human_id,
                turn_id=turn_id,
            )

    assert str(human_id) in str(exc_info.value)
    assert "exact V2 fields" in str(exc_info.value)


async def test_canonical_revision_advances_and_rolls_back_with_transcript(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()

    async with session_factory() as session:
        repository = ChatRepository(session)
        assert await repository.get_canonical_revision(thread_id) == 0
        await repository.create_human_message(
            thread_id=thread_id,
            message_id=uuid4(),
            content="rolled back",
            turn_context=_empty_snapshot(),
            turn_id=uuid4(),
        )
        await repository.advance_canonical_revision(thread_id)
        assert await repository.get_canonical_revision(thread_id) == 1
        await session.rollback()

    async with session_factory() as session:
        repository = ChatRepository(session)
        history = await repository.read_canonical_history(thread_id)
        assert history is not None
        assert history.canonical_revision == 0
        assert history.messages == ()
        thread = await repository.update_thread(thread_id, title="Revision neutral")
        await repository.touch_thread(thread_id)
        await session.commit()
        assert thread.title == "Revision neutral"

    async with session_factory() as session:
        repository = ChatRepository(session)
        assert await repository.get_canonical_revision(thread_id) == 0
        await repository.create_human_message(
            thread_id=thread_id,
            message_id=uuid4(),
            content="committed",
            turn_context=_empty_snapshot(),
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


def test_empty_snapshot_has_no_live_workspace_fallback() -> None:
    snapshot = _empty_snapshot()
    assert snapshot.last_announced_reading_position is None
    assert snapshot.emitted_reading_position is None
    assert CurrentPdfContext().is_empty()
