from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    InvalidChatRegenerationError,
)
from app.chat.repository import ChatRepository
from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
    UnansweredRegenerationReplacementPlan,
)
from app.chat.runs.service import CanonicalRunBaseKind, ChatRunService, PreparedChatRun
from app.chat.schemas import ChatRegenerateRequest, ChatRunRequest
from tests.app.chat_request_helpers import checkpoint_history_dependency
from tests.app.chat_run_service_helpers import _FakeCheckpointHistory
from tests.app.factories import AppTestFactory


@dataclass(frozen=True)
class _AdmittedTurn:
    thread_id: UUID
    prepared: PreparedChatRun
    assistant_id: UUID | None


async def _admit_turn(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    thread_id: UUID,
    checkpoint_history: _FakeCheckpointHistory,
    payload: ChatRunRequest,
    answer: bool,
) -> _AdmittedTurn:
    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_new_run_for_streaming(thread_id=thread_id, payload=payload)
        await session.commit()

    assistant_id = None
    if answer:
        async with session_factory() as session:
            assistant = await ChatRepository(session).create_message(
                thread_id=thread_id,
                role=ChatMessageRole.ai,
                content=f"Answer to {payload.message}",
                turn_id=prepared.turn_id,
            )
            assistant_id = UUID(str(assistant.id))
            await session.commit()
    return _AdmittedTurn(
        thread_id=thread_id,
        prepared=prepared,
        assistant_id=assistant_id,
    )


async def test_prepare_answered_regeneration_targets_human_and_checkpoint_before_it(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpoint_history = _FakeCheckpointHistory(
        before_human_checkpoint_id="cp-before-target-human"
    )
    admitted = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=ChatRunRequest(message="Explain the theorem"),
        answer=True,
    )
    assert admitted.assistant_id is not None

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_regeneration(
            thread_id=thread_id,
            human_message_id=admitted.prepared.human_message_id,
            payload=ChatRegenerateRequest(
                expected_assistant_message_id=admitted.assistant_id
            ),
        )

    assert prepared.human_message_id == admitted.prepared.human_message_id
    assert prepared.turn_id == admitted.prepared.turn_id
    assert prepared.canonical_base.kind == CanonicalRunBaseKind.CHECKPOINT
    assert prepared.canonical_base.checkpoint_ref is not None
    assert (
        prepared.canonical_base.checkpoint_ref.checkpoint_id == "cp-before-target-human"
    )
    assert isinstance(
        prepared.replacement_plan,
        AnsweredRegenerationReplacementPlan,
    )
    assert (
        prepared.replacement_plan.expected_assistant_message_id == admitted.assistant_id
    )
    replay = prepared.agent_input["messages"][-1]
    assert isinstance(replay, HumanMessage)
    assert replay.id == str(admitted.prepared.human_message_id)
    assert replay.content == "Explain the theorem"


async def test_prepare_unanswered_regeneration_reuses_human_without_duplication(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpoint_history = _FakeCheckpointHistory()
    admitted = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=ChatRunRequest(message="Try once"),
        answer=False,
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_regeneration(
            thread_id=thread_id,
            human_message_id=admitted.prepared.human_message_id,
            payload=ChatRegenerateRequest(),
        )

    assert prepared.canonical_base.kind == CanonicalRunBaseKind.CLEAN_ROOT
    assert isinstance(
        prepared.replacement_plan,
        UnansweredRegenerationReplacementPlan,
    )
    assert checkpoint_history.before_turn_calls == []
    async with session_factory() as session:
        visible = [
            message
            for message in await ChatRepository(session).list_messages(thread_id)
            if message.role in (ChatMessageRole.human, ChatMessageRole.ai)
        ]
    assert [(message.id, message.content) for message in visible] == [
        (admitted.prepared.human_message_id, "Try once")
    ]


async def test_regeneration_reuses_frozen_context_after_workspace_changes(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, original_document_id = await app_factory.create_project_with_document(
        title="original.pdf"
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    checkpoint_history = _FakeCheckpointHistory()
    admitted = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=ChatRunRequest(
            message="Explain this page",
            currentPdfName="original.pdf",
            currentPdfDocumentId=str(original_document_id),
        ),
        answer=True,
    )
    assert admitted.assistant_id is not None
    later_document_id = await app_factory.add_project_document(
        project_id,
        title="later.pdf",
    )
    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        await repository.update_thread_workspace_state(
            thread,
            open_document_ids=[later_document_id],
            active_document_id=later_document_id,
            page_by_document_id={later_document_id: 7},
        )
        await session.commit()

    async with session_factory() as session:
        regenerated = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_regeneration(
            thread_id=thread_id,
            human_message_id=admitted.prepared.human_message_id,
            payload=ChatRegenerateRequest(
                expected_assistant_message_id=admitted.assistant_id,
                agentModel="current-model",
            ),
        )

    assert regenerated.context["currentPdfName"] == "original.pdf"
    assert regenerated.context["currentPdfDocumentId"] == str(original_document_id)
    assert regenerated.context["agentModel"] == "current-model"
    assert [
        (type(message), message.content)
        for message in regenerated.agent_input["messages"]
    ] == [
        (type(message), message.content)
        for message in admitted.prepared.agent_input["messages"]
    ]


async def test_regeneration_rejects_stale_nonlatest_and_state_mismatched_targets(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpoint_history = _FakeCheckpointHistory()
    first = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=ChatRunRequest(message="First"),
        answer=True,
    )
    second = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=ChatRunRequest(message="Second"),
        answer=True,
    )
    assert first.assistant_id is not None
    assert second.assistant_id is not None

    async with session_factory() as session:
        service = ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        )
        with pytest.raises(InvalidChatRegenerationError, match="user target is stale"):
            await service.prepare_regeneration(
                thread_id=thread_id,
                human_message_id=first.prepared.human_message_id,
                payload=ChatRegenerateRequest(
                    expected_assistant_message_id=first.assistant_id
                ),
            )
        with pytest.raises(InvalidChatRegenerationError, match="answer state"):
            await service.prepare_regeneration(
                thread_id=thread_id,
                human_message_id=second.prepared.human_message_id,
                payload=ChatRegenerateRequest(),
            )
        with pytest.raises(InvalidChatRegenerationError, match="assistant target"):
            await service.prepare_regeneration(
                thread_id=thread_id,
                human_message_id=second.prepared.human_message_id,
                payload=ChatRegenerateRequest(expected_assistant_message_id=uuid4()),
            )


async def test_noninitial_regeneration_rejects_missing_canonical_predecessor(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    setup_history = _FakeCheckpointHistory()
    await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=setup_history,
        payload=ChatRunRequest(message="First"),
        answer=True,
    )
    second = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=setup_history,
        payload=ChatRunRequest(message="Second"),
        answer=True,
    )
    assert second.assistant_id is not None
    missing_history = _FakeCheckpointHistory(before_human_checkpoint_id=None)

    async with session_factory() as session:
        with pytest.raises(ChatCheckpointUnavailableError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(checkpoint_history=missing_history),
            ).prepare_regeneration(
                thread_id=thread_id,
                human_message_id=second.prepared.human_message_id,
                payload=ChatRegenerateRequest(
                    expected_assistant_message_id=second.assistant_id
                ),
            )


async def test_regeneration_target_projects_answered_and_unanswered_state(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, answered_thread_id = await app_factory.create_thread()
    history = _FakeCheckpointHistory()
    answered = await _admit_turn(
        session_factory=session_factory,
        thread_id=answered_thread_id,
        checkpoint_history=history,
        payload=ChatRunRequest(message="Answered"),
        answer=True,
    )
    assert answered.assistant_id is not None
    _, unanswered_thread_id = await app_factory.create_thread()
    unanswered = await _admit_turn(
        session_factory=session_factory,
        thread_id=unanswered_thread_id,
        checkpoint_history=history,
        payload=ChatRunRequest(message="Unanswered"),
        answer=False,
    )

    async with session_factory() as session:
        service = ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=history),
        )
        answered_target = await service.regeneration_target(
            thread_id=answered_thread_id
        )
        unanswered_target = await service.regeneration_target(
            thread_id=unanswered_thread_id
        )

    assert answered_target.human_message_id == answered.prepared.human_message_id
    assert answered_target.expected_assistant_message_id == answered.assistant_id
    assert unanswered_target.human_message_id == unanswered.prepared.human_message_id
    assert unanswered_target.expected_assistant_message_id is None
