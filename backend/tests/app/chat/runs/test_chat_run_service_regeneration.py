from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.runtime_config import (
    PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
    pdf_chat_agent_config,
    pdf_chat_turn_input_config,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    InvalidChatRegenerationError,
)
from app.documents.models import Document, DocumentChatAnchor
from app.chat.repository import ChatRepository
from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
    UnansweredRegenerationReplacementPlan,
)
from app.chat.runs.commands import ChatSubmitCommand
from app.chat.runs.service import CanonicalRunBaseKind, ChatRunService, PreparedChatRun
from app.core.config import Settings
from app.projects.models import ProjectDocument
from tests.app.chat_message_test_support import (
    chat_message_text_parts,
    list_persisted_chat_messages,
    stage_synthetic_chat_message,
)
from tests.app.chat_request_helpers import (
    chat_regenerate_command,
    chat_run_settings,
    chat_submit_command,
    checkpoint_history_dependency,
    selection_requests,
    workspace_command_fields,
)
from tests.app.chat_agent_helpers import (
    EchoChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)
from tests.app.chat_run_service_helpers import (
    _FakeCheckpointHistory,
    seed_rich_checkpoint_turn,
)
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
    payload: ChatSubmitCommand,
    answer: bool,
    settings: Settings | None = None,
) -> _AdmittedTurn:
    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
            settings=settings or chat_run_settings(),
        ).prepare_new_run_for_streaming(thread_id=thread_id, payload=payload)
        await session.commit()

    assistant_id = None
    if answer:
        async with session_factory() as session:
            human = await session.get(ChatMessage, prepared.human_message_id)
            assert human is not None
            assistant = stage_synthetic_chat_message(
                session,
                message_id=uuid4(),
                thread_id=thread_id,
                role=ChatMessageRole.ai,
                content=f"Answer to {payload.message}",
                turn_id=prepared.turn_id,
                canonical_index=human.canonical_index + 1,
            )
            assistant_id = UUID(str(assistant.id))
            await session.commit()
    return _AdmittedTurn(
        thread_id=thread_id,
        prepared=prepared,
        assistant_id=assistant_id,
    )


async def test_prepare_legacy_answered_regeneration_targets_resolve_same_canonical_turn(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpoint_history = _FakeCheckpointHistory(
        checkpoint_id="cp-before-target-human",
        replay_human_content="Explain the theorem",
    )
    admitted = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_submit_command(message="Explain the theorem"),
        answer=True,
    )
    assert admitted.assistant_id is not None

    async def fail_redundant_latest_human_query(*_args, **_kwargs):
        raise AssertionError("eligibility already resolved the latest human turn")

    monkeypatch.setattr(
        ChatRepository,
        "get_latest_human_message",
        fail_redundant_latest_human_query,
    )

    async with session_factory() as session:
        service = ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
            settings=chat_run_settings(),
        )
        prepared = await service.prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=admitted.prepared.human_message_id,
            payload=chat_regenerate_command(),
        )
        assistant_target_prepared = (
            await service.prepare_regeneration_for_streaming_target(
                thread_id=thread_id,
                target_message_id=admitted.assistant_id,
                payload=chat_regenerate_command(),
            )
        )

    assert prepared.human_message_id == admitted.prepared.human_message_id
    assert prepared.turn_id == admitted.prepared.turn_id
    assert assistant_target_prepared.human_message_id == prepared.human_message_id
    assert assistant_target_prepared.turn_id == prepared.turn_id
    assert assistant_target_prepared.replacement_plan == prepared.replacement_plan
    assert prepared.canonical_base.kind == CanonicalRunBaseKind.CLEAN_ROOT
    assert prepared.canonical_base.checkpoint_ref is None
    assert checkpoint_history.replay_calls == [
        (thread_id, admitted.assistant_id, admitted.prepared.human_message_id, None),
        (thread_id, admitted.assistant_id, admitted.prepared.human_message_id, None),
    ]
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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpoint_history = _FakeCheckpointHistory()
    admitted = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_submit_command(message="Try once"),
        answer=False,
        settings=chat_run_settings(
            llm_model="failed-model",
            llm_base_url="https://failed.example.test/v1",
        ),
    )
    async with session_factory() as session:
        await ChatRepository(session).set_human_input_checkpoint(
            thread_id=thread_id,
            human_message_id=admitted.prepared.human_message_id,
            turn_id=admitted.prepared.turn_id,
            checkpoint_id="canonical-input-checkpoint",
        )
        await session.commit()

    async def fail_redundant_latest_human_query(*_args, **_kwargs):
        raise AssertionError("eligibility already resolved the latest human turn")

    monkeypatch.setattr(
        ChatRepository,
        "get_latest_human_message",
        fail_redundant_latest_human_query,
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
            settings=chat_run_settings(
                llm_model="retry-model",
                llm_base_url="https://retry.example.test/v1",
            ),
        ).prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=admitted.prepared.human_message_id,
            payload=chat_regenerate_command(),
        )

    assert prepared.canonical_base.kind == CanonicalRunBaseKind.CLEAN_ROOT
    assert prepared.input_checkpoint_id == "canonical-input-checkpoint"
    assert isinstance(
        prepared.replacement_plan,
        UnansweredRegenerationReplacementPlan,
    )
    assert checkpoint_history.replay_calls == []
    assert checkpoint_history.input_checkpoint_calls == [
        (
            thread_id,
            admitted.prepared.human_message_id,
            "canonical-input-checkpoint",
            None,
        )
    ]
    retry_route = prepared.context.agent_runtime_override.resolved_route
    assert retry_route is not None
    assert retry_route.remote_model_id == "retry-model"
    async with session_factory() as session:
        visible = [
            message
            for message in await list_persisted_chat_messages(session, thread_id)
            if message.role in (ChatMessageRole.human, ChatMessageRole.ai)
        ]
    assert [(message.id, chat_message_text_parts(message)) for message in visible] == [
        (admitted.prepared.human_message_id, ("Try once",))
    ]


async def test_prepare_unanswered_regeneration_rejects_missing_input_checkpoint(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpoint_history = _FakeCheckpointHistory()
    admitted = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_submit_command(message="Pre-cutover unanswered question"),
        answer=False,
    )

    async with session_factory() as session:
        with pytest.raises(ChatCheckpointUnavailableError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(checkpoint_history=checkpoint_history),
                settings=chat_run_settings(),
            ).prepare_regeneration_for_streaming_target(
                thread_id=thread_id,
                target_message_id=admitted.prepared.human_message_id,
                payload=chat_regenerate_command(),
            )

    assert checkpoint_history.replay_calls == []
    assert checkpoint_history.input_checkpoint_calls == []
    async with session_factory() as session:
        [human] = await list_persisted_chat_messages(session, thread_id)
    assert human.id == admitted.prepared.human_message_id
    assert chat_message_text_parts(human) == ("Pre-cutover unanswered question",)


async def test_prepare_noninitial_unanswered_regeneration_uses_input_checkpoint_on_canonical_predecessor(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    admission_history = _FakeCheckpointHistory(
        checkpoint_id="canonical-first-assistant"
    )
    first = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=admission_history,
        payload=chat_submit_command(message="First"),
        answer=True,
    )
    assert first.assistant_id is not None
    second = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=admission_history,
        payload=chat_submit_command(message="Second unanswered"),
        answer=False,
    )
    assert second.prepared.canonical_base.kind is CanonicalRunBaseKind.CHECKPOINT
    async with session_factory() as session:
        await ChatRepository(session).set_human_input_checkpoint(
            thread_id=thread_id,
            human_message_id=second.prepared.human_message_id,
            turn_id=second.prepared.turn_id,
            checkpoint_id="second-input-checkpoint",
        )
        await session.commit()

    restarted_history = _FakeCheckpointHistory(
        checkpoint_id="canonical-first-assistant"
    )
    async with session_factory() as session:
        retried = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=restarted_history),
            settings=chat_run_settings(),
        ).prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=second.prepared.human_message_id,
            payload=chat_regenerate_command(),
        )

    assert retried.human_message_id == second.prepared.human_message_id
    assert retried.turn_id == second.prepared.turn_id
    assert retried.canonical_base == second.prepared.canonical_base
    assert retried.input_checkpoint_id == "second-input-checkpoint"
    assert restarted_history.input_checkpoint_calls == [
        (
            thread_id,
            second.prepared.human_message_id,
            "second-input-checkpoint",
            second.prepared.canonical_base.checkpoint_ref,
        )
    ]


@pytest.mark.parametrize("answer_kind", ["unanswered", "native", "legacy"])
async def test_regeneration_selects_sql_predecessor_when_graph_branch_differs(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    *,
    answer_kind: str,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    checkpointer = create_memory_checkpointer()
    first_turn_id, first_human_id, first_assistant_id = (uuid4() for _ in range(3))
    turn_id, human_id, assistant_id = (uuid4() for _ in range(3))
    predecessor = await seed_rich_checkpoint_turn(
        checkpointer,
        session_factory=session_factory,
        thread_id=thread_id,
        turn_id=first_turn_id,
        human_message_id=first_human_id,
        assistant_message_id=first_assistant_id,
        human_content="Accepted question",
        assistant_message=AIMessage(content="Accepted answer"),
    )
    agent = create_test_pdf_chat_agent(
        model=EchoChatModel(),
        checkpointer=checkpointer,
        session_factory=session_factory,
    )
    history = PdfChatCheckpointHistory(agent=agent, checkpointer=checkpointer)
    accepted_messages = await history.messages_for_checkpoint(
        thread_id=thread_id, ref=predecessor
    )
    input_config = await agent.aseed_turn_input(
        {
            "messages": [
                *accepted_messages,
                HumanMessage(content="Target question", id=str(human_id)),
            ]
        },
        pdf_chat_turn_input_config(
            str(thread_id),
            checkpoint_id=PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
            turn_id=str(turn_id),
            human_message_id=str(human_id),
        ),
    )
    seeded_checkpoint_id = input_config["configurable"]["checkpoint_id"]
    input_state = await agent.aget_state(input_config)
    assert input_state.parent_config is not None
    assert (
        input_state.parent_config["configurable"]["checkpoint_id"]
        != predecessor.checkpoint_id
    )
    assert [
        message.content
        for message in input_state.values["messages"]
        if isinstance(message, HumanMessage)
    ] == ["Accepted question", "Target question"]

    input_checkpoint_id = seeded_checkpoint_id
    target_ref = None
    if answer_kind != "unanswered":
        await agent.ainvoke(
            None,
            config=pdf_chat_agent_config(
                str(thread_id),
                checkpoint_id=seeded_checkpoint_id,
                turn_id=str(turn_id),
                assistant_run_id=str(assistant_id),
            ),
            context=_pdf_chat_model_call_context(
                project_id=str(project_id),
                correlation_thread_id=str(thread_id),
                correlation_chat_message_id=str(assistant_id),
                correlation_chat_turn_id=str(turn_id),
            ),
        )
        target_ref = await history.canonical_ref_for_completed_assistant(
            thread_id=thread_id, turn_id=turn_id, assistant_run_id=assistant_id
        )
        if answer_kind == "legacy":
            input_checkpoint_id = None

    abandoned = await seed_rich_checkpoint_turn(
        checkpointer,
        session_factory=session_factory,
        thread_id=thread_id,
        turn_id=uuid4(),
        human_message_id=uuid4(),
        assistant_message_id=uuid4(),
        human_content="Unaccepted graph branch",
        assistant_message=AIMessage(content="Unaccepted answer"),
        checkpoint_ref=predecessor,
    )
    latest = await agent.aget_state(pdf_chat_agent_config(str(thread_id)))
    assert [
        message.content
        for message in latest.values["messages"]
        if isinstance(message, HumanMessage)
    ] == ["Accepted question", "Unaccepted graph branch"]

    async with session_factory() as session:
        stage_synthetic_chat_message(
            session,
            message_id=first_human_id,
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="Accepted question",
            turn_id=first_turn_id,
            canonical_index=0,
        )
        stage_synthetic_chat_message(
            session,
            message_id=first_assistant_id,
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Accepted answer",
            turn_id=first_turn_id,
            canonical_index=1,
            metadata_json={"checkpoint_id": predecessor.checkpoint_id},
        )
        human = stage_synthetic_chat_message(
            session,
            message_id=human_id,
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="Target question",
            turn_id=turn_id,
            canonical_index=2,
        )
        human.input_checkpoint_id = input_checkpoint_id
        if target_ref is not None:
            stage_synthetic_chat_message(
                session,
                message_id=assistant_id,
                thread_id=thread_id,
                role=ChatMessageRole.ai,
                content="Target answer",
                turn_id=turn_id,
                canonical_index=3,
                metadata_json={"checkpoint_id": target_ref.checkpoint_id},
            )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, history, settings=chat_run_settings()
        ).prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=human_id,
            payload=chat_regenerate_command(),
        )

    assert prepared.canonical_base.checkpoint_ref == predecessor
    assert prepared.canonical_base.checkpoint_ref is not None
    assert prepared.canonical_base.checkpoint_ref != abandoned
    assert prepared.human_message_id == human_id
    assert prepared.turn_id == turn_id
    assert prepared.input_checkpoint_id == input_checkpoint_id
    assert [message.content for message in prepared.agent_input["messages"]] == [
        "Target question"
    ]

    replay_assistant_id = uuid4()
    continued = await agent.ainvoke(
        None if prepared.input_checkpoint_id is not None else prepared.agent_input,
        config=pdf_chat_agent_config(
            str(thread_id),
            checkpoint_id=(
                prepared.input_checkpoint_id
                if prepared.input_checkpoint_id is not None
                else prepared.canonical_base.checkpoint_ref.checkpoint_id
            ),
            turn_id=str(prepared.turn_id),
            assistant_run_id=str(replay_assistant_id),
        ),
        context=_pdf_chat_model_call_context(
            project_id=str(project_id),
            correlation_thread_id=str(thread_id),
            correlation_chat_message_id=str(replay_assistant_id),
            correlation_chat_turn_id=str(prepared.turn_id),
        ),
    )
    assert [
        message.content
        for message in continued["messages"]
        if isinstance(message, HumanMessage)
    ] == ["Accepted question", "Target question"]
    assert continued["messages"][-1].content == "Echo: Target question"


async def test_regeneration_duplicate_index_zero_is_not_treated_as_initial(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    preceding_turn_id = uuid4()
    target_turn_id = uuid4()
    preceding_assistant_id = UUID(int=1)
    target_human_id = UUID(int=2)
    target_assistant_id = UUID(int=3)
    async with session_factory() as session:
        for message_id, role, content, turn_id in (
            (
                preceding_assistant_id,
                ChatMessageRole.ai,
                "preceding answer",
                preceding_turn_id,
            ),
            (
                target_human_id,
                ChatMessageRole.human,
                "target question",
                target_turn_id,
            ),
            (
                target_assistant_id,
                ChatMessageRole.ai,
                "target answer",
                target_turn_id,
            ),
        ):
            stage_synthetic_chat_message(
                session,
                message_id=message_id,
                thread_id=thread_id,
                role=role,
                content=content,
                turn_id=turn_id,
                canonical_index=0,
            )
        await session.commit()

    checkpoint_history = _FakeCheckpointHistory()
    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
            settings=chat_run_settings(),
        ).prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=target_assistant_id,
            payload=chat_regenerate_command(),
        )

    assert prepared.canonical_base.kind is CanonicalRunBaseKind.CHECKPOINT
    assert checkpoint_history.replay_calls == [
        (
            thread_id,
            target_assistant_id,
            target_human_id,
            prepared.canonical_base.checkpoint_ref,
        )
    ]
    assert prepared.canonical_base.checkpoint_ref is not None
    assert prepared.canonical_base.checkpoint_ref.turn_id == preceding_turn_id
    assert (
        prepared.canonical_base.checkpoint_ref.producer_assistant_run_id
        == preceding_assistant_id
    )


async def test_regeneration_reuses_frozen_context_after_workspace_and_unlink_changes(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, original_document_id = await app_factory.create_project_with_document(
        title="original.pdf"
    )
    second_document_id = await app_factory.add_project_document(
        project_id,
        title="second.pdf",
        with_ocr=False,
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    checkpoint_history = _FakeCheckpointHistory()
    original_document_id_string = str(original_document_id)
    frozen_selection = {
        "document_id": original_document_id_string,
        "document_title": "original.pdf",
        "pages": [
            {
                "page_index": 1,
                "rects": [{"x0": 10.0, "y0": 20.0, "x1": 30.0, "y1": 40.0}],
            }
        ],
        "text": "Frozen selected theorem text",
    }
    second_frozen_selection = {
        "document_id": str(second_document_id),
        "document_title": "second.pdf",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
            }
        ],
        "text": "Second frozen excerpt",
    }
    submitted_selections = [
        {key: value for key, value in selection.items() if key != "document_title"}
        for selection in (frozen_selection, second_frozen_selection)
    ]
    async with session_factory() as session:
        await ChatRepository(session).update_thread_workspace_state(
            thread_id,
            open_document_ids=[original_document_id, second_document_id],
            active_document_id=original_document_id,
            page_by_document_id={original_document_id: 2, second_document_id: 1},
        )
        await session.commit()

    admitted = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_submit_command(
            message="Explain this page",
            selections=selection_requests(*submitted_selections),
            **workspace_command_fields(
                open_document_ids=(original_document_id, second_document_id),
                active_document_id=original_document_id,
                page_by_document_id={
                    original_document_id: 2,
                    second_document_id: 1,
                },
            ),
        ),
        answer=True,
        settings=chat_run_settings(
            llm_model="admitted-model",
            llm_base_url="https://admitted.example.test/v1",
        ),
    )
    assert admitted.assistant_id is not None
    admitted_route = admitted.prepared.context.agent_runtime_override.resolved_route
    assert admitted_route is not None
    assert admitted_route.remote_model_id == "admitted-model"

    async with session_factory() as session:
        repository = ChatRepository(session)
        admitted_human = await repository.get_message(
            thread_id,
            admitted.prepared.human_message_id,
        )
        admitted_thread = await repository.get_thread_basic(thread_id)
        assert admitted_thread is not None
        assert isinstance(admitted_thread.metadata_json, dict)
        assert "context_baseline" not in admitted_thread.metadata_json
        assert "project_document_snapshot_ledger" not in admitted_thread.metadata_json
        admitted_anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor)
                    .where(
                        DocumentChatAnchor.message_id
                        == admitted.prepared.human_message_id
                    )
                    .order_by(DocumentChatAnchor.selection_index)
                )
            ).all()
        )

    assert admitted_human is not None
    admitted_metadata = deepcopy(admitted_human.metadata_json)
    admitted_anchor_facts = [
        (
            UUID(str(anchor.id)),
            UUID(str(anchor.document_id)),
            anchor.selection_index,
            deepcopy(anchor.pages_json),
        )
        for anchor in admitted_anchors
    ]

    assert admitted_metadata == {
        "selections": [
            {
                **{
                    key: value
                    for key, value in frozen_selection.items()
                    if key != "text"
                },
                "selected_text": frozen_selection["text"],
            },
            {
                **{
                    key: value
                    for key, value in second_frozen_selection.items()
                    if key != "text"
                },
                "selected_text": second_frozen_selection["text"],
            },
        ],
    }
    assert [
        (document_id, selection_index)
        for _, document_id, selection_index, _ in admitted_anchor_facts
    ] == [
        (original_document_id, 0),
        (second_document_id, 1),
    ]
    assert all(anchor.selected_text is None for anchor in admitted_anchors)

    later_document_id = await app_factory.add_project_document(
        project_id,
        title="later.pdf",
    )
    async with session_factory() as session:
        repository = ChatRepository(session)
        original_document = await session.get(Document, original_document_id)
        second_document = await session.get(Document, second_document_id)
        assert original_document is not None
        assert second_document is not None
        original_document.title = "renamed-original.pdf"
        second_document.title = "renamed-second.pdf"
        original_project_link = await session.scalar(
            select(ProjectDocument).where(
                ProjectDocument.project_id == project_id,
                ProjectDocument.document_id == original_document_id,
            )
        )
        assert original_project_link is not None
        await session.delete(original_project_link)
        await repository.update_thread_workspace_state(
            thread_id,
            open_document_ids=[later_document_id],
            active_document_id=later_document_id,
            page_by_document_id={later_document_id: 7},
        )
        await session.commit()

    async with session_factory() as session:
        regenerated = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
            settings=chat_run_settings(
                llm_model="current-model",
                llm_base_url="https://current.example.test/v1",
            ),
        ).prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=admitted.assistant_id,
            payload=chat_regenerate_command(),
        )
        thread = await ChatRepository(session).get_thread_basic(thread_id)
        assert thread is not None
        workspace_after_regeneration = await ChatRepository(
            session
        ).read_thread_workspace_state(thread)
        regenerated_human = await ChatRepository(session).get_message(
            thread_id,
            admitted.prepared.human_message_id,
        )
        regenerated_anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor)
                    .where(
                        DocumentChatAnchor.message_id
                        == admitted.prepared.human_message_id
                    )
                    .order_by(DocumentChatAnchor.selection_index)
                )
            ).all()
        )

    assert workspace_after_regeneration.open_document_ids == (later_document_id,)
    assert workspace_after_regeneration.active_document_id == later_document_id
    assert workspace_after_regeneration.page_by_document_id == {later_document_id: 7}
    assert regenerated_human is not None
    assert regenerated_human.metadata_json == admitted_metadata
    assert isinstance(thread.metadata_json, dict)
    assert "context_baseline" not in thread.metadata_json
    assert "project_document_snapshot_ledger" not in thread.metadata_json
    assert [
        (
            UUID(str(anchor.id)),
            UUID(str(anchor.document_id)),
            anchor.selection_index,
            deepcopy(anchor.pages_json),
        )
        for anchor in regenerated_anchors
    ] == admitted_anchor_facts
    assert all(anchor.selected_text is None for anchor in regenerated_anchors)

    assert regenerated.context.current_pdf.to_metadata() == {
        "name": "later.pdf",
        "reference": "later.pdf.pdf",
        "document_id": str(later_document_id),
        "page": {"page_index": 6, "markdown_window": None},
    }
    regenerated_route = regenerated.context.agent_runtime_override.resolved_route
    assert regenerated_route is not None
    assert regenerated_route.remote_model_id == "current-model"
    baseline_snapshots = regenerated.context.baseline.project_document_snapshots
    assert {snapshot.id: snapshot.title for snapshot in baseline_snapshots} == {
        str(second_document_id): "renamed-second.pdf",
        str(later_document_id): "later.pdf",
    }

    messages = regenerated.agent_input["messages"]
    assert len(messages) == 2
    system_message, human_message = messages
    assert isinstance(system_message, SystemMessage)
    assert system_message.content == "checkpoint context"
    assert isinstance(human_message, HumanMessage)
    assert human_message.id == str(admitted.prepared.human_message_id)
    assert human_message.content == "checkpoint human input"


async def test_regeneration_rejects_missing_foreign_and_stale_targets(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpoint_history = _FakeCheckpointHistory()
    first = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_submit_command(message="First"),
        answer=True,
    )
    second = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_submit_command(message="Second"),
        answer=True,
    )
    assert first.assistant_id is not None
    assert second.assistant_id is not None
    _, foreign_thread_id = await app_factory.create_thread()
    foreign = await _admit_turn(
        session_factory=session_factory,
        thread_id=foreign_thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_submit_command(message="Foreign"),
        answer=True,
    )
    assert foreign.assistant_id is not None

    async with session_factory() as session:
        service = ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
            settings=chat_run_settings(),
        )
        canonical_messages = await list_persisted_chat_messages(
            service.repository.session, thread_id
        )
        canonical_snapshot = [
            (
                message.id,
                message.role,
                chat_message_text_parts(message),
                deepcopy(message.metadata_json),
            )
            for message in canonical_messages
        ]
        checkpoint_calls_before_stale_target = list(checkpoint_history.replay_calls)
        for rejected_target in (
            uuid4(),
            foreign.assistant_id,
            first.assistant_id,
        ):
            with pytest.raises(
                InvalidChatRegenerationError,
                match="message target is stale",
            ):
                await service.prepare_regeneration_for_streaming_target(
                    thread_id=thread_id,
                    target_message_id=rejected_target,
                    payload=chat_regenerate_command(),
                )
        assert checkpoint_history.replay_calls == checkpoint_calls_before_stale_target
        assert [
            (
                message.id,
                message.role,
                chat_message_text_parts(message),
                deepcopy(message.metadata_json),
            )
            for message in await list_persisted_chat_messages(
                service.repository.session, thread_id
            )
        ] == canonical_snapshot

        current = await service.prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=second.assistant_id,
            payload=chat_regenerate_command(),
        )
        assert isinstance(
            current.replacement_plan,
            AnsweredRegenerationReplacementPlan,
        )
        assert (
            current.replacement_plan.expected_assistant_message_id
            == second.assistant_id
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
        payload=chat_submit_command(message="First"),
        answer=True,
    )
    second = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=setup_history,
        payload=chat_submit_command(message="Second"),
        answer=True,
    )
    assert second.assistant_id is not None
    missing_history = _FakeCheckpointHistory(checkpoint_id=None)

    async with session_factory() as session:
        with pytest.raises(ChatCheckpointUnavailableError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(checkpoint_history=missing_history),
                settings=chat_run_settings(),
            ).prepare_regeneration_for_streaming_target(
                thread_id=thread_id,
                target_message_id=second.assistant_id,
                payload=chat_regenerate_command(),
            )
