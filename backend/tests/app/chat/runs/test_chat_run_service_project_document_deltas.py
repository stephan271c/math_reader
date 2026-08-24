from __future__ import annotations

from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.runs.service import ChatRunService
from app.documents.models import Document
from tests.app.chat_message_test_support import (
    list_persisted_chat_messages,
    stage_synthetic_chat_message,
)
from tests.app.chat_request_helpers import (
    chat_run_settings,
    chat_submit_command,
    checkpoint_history_dependency,
)
from tests.app.chat_run_service_helpers import _FakeCheckpointHistory
from tests.app.factories import AppTestFactory


async def test_document_delta_is_rendered_without_durable_turn_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Original.pdf"
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        initial = await ChatRunService(
            session,
            checkpoint_history_dependency(),
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Establish baseline"),
        )
        stage_synthetic_chat_message(
            session,
            message_id=uuid4(),
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="answer",
            turn_id=initial.turn_id,
            canonical_index=1,
        )
        await session.commit()

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.title = "Renamed.pdf"
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Notice the rename"),
        )
        await session.commit()

    context_message = prepared.agent_input["messages"][0]
    assert "<project_document_changed>" in str(context_message.content)
    assert "Renamed.pdf" in str(context_message.content)
    async with session_factory() as session:
        stored_messages = await list_persisted_chat_messages(session, thread_id)

    assert stored_messages[-1].metadata_json is None
    assert [message.role for message in stored_messages] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
        ChatMessageRole.human,
    ]
