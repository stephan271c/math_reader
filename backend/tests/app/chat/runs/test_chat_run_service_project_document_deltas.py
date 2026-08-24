from __future__ import annotations

from uuid import UUID, uuid4

from langchain_core.messages import HumanMessage, SystemMessage
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.checkpoints import CanonicalCheckpointError, CanonicalCheckpointRef
from app.chat.context.checkpoint_context import (
    CHECKPOINT_CONTEXT_FACTS_KEY,
    CheckpointContextFacts,
    CheckpointContextResult,
)
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatCheckpointUnavailableError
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


class _InvalidCheckpointContextHistory(_FakeCheckpointHistory):
    async def context_facts_for_checkpoint(
        self,
        *,
        thread_id: UUID,
        ref: CanonicalCheckpointRef,
    ) -> CheckpointContextResult:
        del thread_id, ref
        raise CanonicalCheckpointError("Checkpoint context facts are invalid.")


async def test_pre_sidecar_checkpoint_resyncs_once_then_uses_current_facts(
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
            payload=chat_submit_command(
                message="Resume migrated history",
                workspace_open_document_ids=(document_id,),
                workspace_active_document_id=document_id,
                workspace_page_by_document_id={document_id: 3},
            ),
        )
        stage_synthetic_chat_message(
            session,
            message_id=uuid4(),
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="compatibility answer",
            turn_id=prepared.turn_id,
            canonical_index=3,
        )
        await session.commit()

    context_message = prepared.agent_input["messages"][0]
    assert isinstance(context_message, SystemMessage)
    assert "<project_document_added>" in str(context_message.content)
    assert "Renamed.pdf" in str(context_message.content)
    assert "<reading_position>" in str(context_message.content)
    compatibility_human = prepared.agent_input["messages"][-1]
    assert isinstance(compatibility_human, HumanMessage)
    checkpoint_facts = CheckpointContextFacts.from_metadata(
        compatibility_human.response_metadata[CHECKPOINT_CONTEXT_FACTS_KEY]
    )

    async with session_factory() as session:
        subsequent = await ChatRunService(
            session,
            checkpoint_history_dependency(
                checkpoint_history=_FakeCheckpointHistory(
                    checkpoint_context=CheckpointContextResult.present(checkpoint_facts)
                )
            ),
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Continue with current facts",
                workspace_open_document_ids=(document_id,),
                workspace_active_document_id=document_id,
                workspace_page_by_document_id={document_id: 3},
            ),
        )
        await session.commit()

    assert len(subsequent.agent_input["messages"]) == 1
    assert isinstance(subsequent.agent_input["messages"][0], HumanMessage)
    async with session_factory() as session:
        stored_messages = await list_persisted_chat_messages(session, thread_id)

    assert stored_messages[-1].metadata_json is None
    assert [message.role for message in stored_messages] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
        ChatMessageRole.human,
        ChatMessageRole.ai,
        ChatMessageRole.human,
    ]


async def test_invalid_selected_checkpoint_context_is_an_operation_local_conflict(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    existing_human_id = uuid4()
    existing_assistant_id = uuid4()
    async with session_factory() as session:
        turn_id = uuid4()
        stage_synthetic_chat_message(
            session,
            message_id=existing_human_id,
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="Retained question",
            turn_id=turn_id,
            canonical_index=0,
        )
        stage_synthetic_chat_message(
            session,
            message_id=existing_assistant_id,
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Retained answer",
            turn_id=turn_id,
            canonical_index=1,
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(
            ChatCheckpointUnavailableError,
            match="canonical checkpoint context is unavailable",
        ):
            await ChatRunService(
                session,
                checkpoint_history_dependency(
                    checkpoint_history=_InvalidCheckpointContextHistory()
                ),
                settings=chat_run_settings(),
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=chat_submit_command(message="Unavailable continuation"),
            )
        await session.rollback()

    async with session_factory() as session:
        messages = await list_persisted_chat_messages(session, thread_id)

    assert [message.id for message in messages] == [
        existing_human_id,
        existing_assistant_id,
    ]
