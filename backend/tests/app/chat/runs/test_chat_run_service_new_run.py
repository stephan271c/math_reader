from __future__ import annotations

from dataclasses import fields
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import TypeAdapter
from sqlalchemy import event, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.runs.service as chat_run_service_module
from tests.app.chat.agent.checkpoint_test_support import create_test_checkpoint_history
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.runtime_config import PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID
from app.chat.checkpoints import CanonicalCheckpointRef
from app.chat.context.checkpoint_context import (
    CHECKPOINT_CONTEXT_FACTS_KEY,
    CheckpointContextFacts,
    CheckpointContextResult,
)
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatSelectionContextInvalidError,
    ChatWorkspaceStateInvalidError,
    ThreadNotFoundError,
)
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import (
    CHAT_TITLE_SOURCE_FALLBACK,
    CHAT_TITLE_SOURCE_METADATA_KEY,
    ChatRepository,
)
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.runs.replacement import apply_replacement_plan
from app.chat.runs.commands import ChatSubmitCommand
from app.chat.runs.service import (
    CanonicalRunBase,
    CanonicalRunBaseKind,
    ChatRunService,
    PreparedChatRun,
)
from app.chat.schemas import (
    ActiveSelectionRequest,
    ChatStreamRequest,
    ChatStreamSubmitRequest,
)
from app.documents.models import Document, DocumentChatAnchor
from app.core.exceptions import ConflictError
from app.llm_registry.contracts import ApiKeySecret
from app.llm_registry.models import LlmTaskSelection
from app.llm_registry.route_authority import LlmTaskRouter
from app.llm_registry.task_routing import LlmTaskKind, ResolvedLlmRoute
from tests.app.chat_message_test_support import (
    chat_message_text_parts,
    list_persisted_chat_messages,
    stage_synthetic_chat_message,
    synthetic_chat_message_storage_fields,
)
from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import (
    chat_edit_command,
    chat_regenerate_command,
    chat_run_settings,
    chat_submit_command,
    checkpoint_history_dependency,
    empty_workspace_state_payload,
    selection_requests,
    workspace_command_fields,
)
from tests.app.chat_run_service_helpers import (
    _FakeCheckpointHistory,
    seed_rich_checkpoint_turn,
)
from tests.app.chat_agent_helpers import _prepared_pdf_chat_context


_CHAT_STREAM_REQUEST_ADAPTER = TypeAdapter(ChatStreamRequest)


def _valid_chat_selection() -> dict[str, object]:
    return {
        "document_id": str(uuid4()),
        "text": "selected text",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
    }


def _admit_public_submit_selection(
    selection: dict[str, object],
) -> ActiveSelectionRequest:
    request = _CHAT_STREAM_REQUEST_ADAPTER.validate_python(
        {
            "command": "submit",
            "text": "question",
            "selections": [selection],
            "workspaceState": empty_workspace_state_payload(),
        }
    ).root
    assert isinstance(request, ChatStreamSubmitRequest)
    return request.selections[0]


def _selection_for(document_id: UUID, *, text_value: str) -> dict[str, object]:
    return {
        "document_id": str(document_id),
        "text": text_value,
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
    }


def test_prepared_chat_run_detaches_all_mutable_prompt_input() -> None:
    system_message = SystemMessage(
        content=[{"type": "text", "text": "System original"}],
        additional_kwargs={"system": {"flags": ["original"]}},
        id="system-1",
        response_metadata={"usage": {"input_tokens": 1}},
        custom_extension={"labels": ["system"]},
    )
    human_message = HumanMessage(
        content=[{"type": "text", "text": "Human original"}],
        additional_kwargs={"human": {"flags": ["original"]}},
        id="human-1",
        response_metadata={"usage": {"input_tokens": 2}},
        custom_extension={"labels": ["human"]},
    )
    context = _prepared_pdf_chat_context(project_id=uuid4())
    prepared = PreparedChatRun(
        thread_id=uuid4(),
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": [system_message, human_message]},
        context=context,
        canonical_base=CanonicalRunBase.initial(),
    )

    system_message.content[0]["text"] = "Caller system mutation"
    system_message.additional_kwargs["system"]["flags"].append("caller")
    system_message.response_metadata["usage"]["input_tokens"] = 99
    getattr(system_message, "custom_extension")["labels"].append("caller")
    human_message.content[0]["text"] = "Caller human mutation"
    human_message.additional_kwargs["human"]["flags"].append("caller")
    human_message.response_metadata["usage"]["input_tokens"] = 99
    getattr(human_message, "custom_extension")["labels"].append("caller")
    first_input = prepared.agent_input
    first_context = prepared.context
    owned_system, owned_human = first_input["messages"]

    assert isinstance(owned_system, SystemMessage)
    assert isinstance(owned_human, HumanMessage)
    assert owned_system is not system_message
    assert owned_human is not human_message
    assert owned_system.content == [{"type": "text", "text": "System original"}]
    assert owned_human.content == [{"type": "text", "text": "Human original"}]
    assert owned_system.additional_kwargs == {"system": {"flags": ["original"]}}
    assert owned_human.additional_kwargs == {"human": {"flags": ["original"]}}
    assert owned_system.id == "system-1"
    assert owned_human.id == "human-1"
    assert owned_system.response_metadata == {"usage": {"input_tokens": 1}}
    assert owned_human.response_metadata == {"usage": {"input_tokens": 2}}
    assert getattr(owned_system, "custom_extension") == {"labels": ["system"]}
    assert getattr(owned_human, "custom_extension") == {"labels": ["human"]}

    owned_human.content[0]["text"] = "Consumer mutation"
    second_input = prepared.agent_input

    assert second_input is not first_input
    assert second_input["messages"] is not first_input["messages"]
    assert second_input["messages"][0] is not owned_system
    assert second_input["messages"][1] is not owned_human
    assert second_input["messages"][1].content == [
        {"type": "text", "text": "Human original"}
    ]
    assert human_message.content == [{"type": "text", "text": "Caller human mutation"}]
    second_context = prepared.context
    assert second_context is first_context
    assert second_context.baseline.initial_current_pdf.name is None


@pytest.mark.parametrize("operation", ["new", "edit", "regenerate"])
async def test_run_preparers_share_thread_not_found_boundary(
    session_factory: async_sessionmaker[AsyncSession],
    operation: str,
) -> None:
    missing_thread_id = uuid4()
    service: ChatRunService
    async with session_factory() as session:
        service = ChatRunService(
            session,
            checkpoint_history_dependency(),
            settings=chat_run_settings(),
        )
        with pytest.raises(ThreadNotFoundError):
            if operation == "new":
                await service.prepare_new_run_for_streaming(
                    thread_id=missing_thread_id,
                    payload=chat_submit_command(message="Question"),
                )
            elif operation == "edit":
                await service.prepare_edit_for_streaming(
                    thread_id=missing_thread_id,
                    human_message_id=uuid4(),
                    payload=chat_edit_command(message="Edited question"),
                )
            else:
                await service.prepare_regeneration_for_streaming_target(
                    thread_id=missing_thread_id,
                    target_message_id=uuid4(),
                    payload=chat_regenerate_command(),
                )


def test_agent_runtime_override_rejects_raw_api_key_contract() -> None:
    assert "api_key" not in {field.name for field in fields(AgentRuntimeOverride)}


@pytest.mark.parametrize("checkpoint_ref", ["checkpoint", UUID(int=1), object()])
def test_canonical_run_base_rejects_noncanonical_checkpoint_reference(
    checkpoint_ref: object,
) -> None:
    with pytest.raises(ValueError, match="checkpoint reference"):
        CanonicalRunBase(  # type: ignore[arg-type]
            kind=CanonicalRunBaseKind.CHECKPOINT,
            checkpoint_ref=checkpoint_ref,
        )


def test_canonical_run_base_rejects_clean_root_as_canonical_reference() -> None:
    with pytest.raises(ValueError, match="checkpoint reference"):
        CanonicalRunBase.checkpoint(
            CanonicalCheckpointRef(
                checkpoint_id=PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
                turn_id=uuid4(),
                producer_assistant_run_id=uuid4(),
            )
        )


async def test_compact_selection_survives_edit_and_regeneration(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    selection = _selection_for(document_id, text_value="compact selection")
    checkpoint_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        admitted = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="original question", selections=selection_requests(selection)
            ),
        )
        await session.commit()

    admitted_system = admitted.agent_input["messages"][0]
    assert isinstance(admitted_system, SystemMessage)
    assert "compact selection" in admitted_system.content

    async with session_factory() as session:
        message = await session.get(ChatMessage, admitted.human_message_id)
        anchor = await session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.message_id == admitted.human_message_id
            )
        )

    assert message is not None
    assert message.metadata_json is not None
    assert set(message.metadata_json["selections"][0]) == {
        "document_id",
        "document_title",
        "pages",
        "selected_text",
    }
    assert anchor is not None

    async with session_factory() as session:
        await ChatRepository(session).set_human_input_checkpoint(
            thread_id=thread_id,
            human_message_id=admitted.human_message_id,
            turn_id=admitted.turn_id,
            checkpoint_id="original-input-checkpoint",
        )
        edited = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
            settings=chat_run_settings(),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=admitted.human_message_id,
            payload=chat_edit_command(message="edited question"),
        )
        await apply_replacement_plan(
            repository=ChatRepository(session),
            thread_id=thread_id,
            replacement_plan=edited.replacement_plan,
        )
        await ChatRepository(session).set_human_input_checkpoint(
            thread_id=thread_id,
            human_message_id=admitted.human_message_id,
            turn_id=edited.turn_id,
            checkpoint_id="edited-input-checkpoint",
        )
        await session.commit()

    async with session_factory() as session:
        edited_message = await session.get(ChatMessage, admitted.human_message_id)
        edited_anchor = await session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.message_id == admitted.human_message_id
            )
        )
        regenerated = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
            settings=chat_run_settings(),
        ).prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=admitted.human_message_id,
            payload=chat_regenerate_command(),
        )

    assert edited_message is not None
    assert edited_message.metadata_json is not None
    assert set(edited_message.metadata_json["selections"][0]) == {
        "document_id",
        "document_title",
        "pages",
        "selected_text",
    }
    assert edited_anchor is not None
    edited_system = edited.agent_input["messages"][0]
    assert isinstance(edited_system, SystemMessage)
    assert edited_system.content == "checkpoint context"
    regenerated_system = regenerated.agent_input["messages"][0]
    assert isinstance(regenerated_system, SystemMessage)
    assert regenerated_system.content == "checkpoint context"


async def test_later_new_run_uses_latest_canonical_assistant_base(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "first question"),
            (ChatMessageRole.ai, "first answer"),
        ],
    )
    checkpoint_history = _FakeCheckpointHistory(
        checkpoint_id="canonical-assistant-checkpoint"
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="follow-up"),
        )

    assert prepared.canonical_base.kind == CanonicalRunBaseKind.CHECKPOINT
    assert (
        prepared.canonical_base.checkpoint_ref == checkpoint_history.resolved_head_ref
    )


async def test_later_submit_selects_canonical_rich_head_not_raw_latest(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpointer = create_memory_checkpointer()
    history = create_test_checkpoint_history(checkpointer=checkpointer)

    async with session_factory() as session:
        first = await ChatRunService(
            session,
            history,
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Canonical checkpoint question"),
        )
        await session.commit()

    canonical_assistant_id = uuid4()
    canonical_ref = await seed_rich_checkpoint_turn(
        checkpointer,
        session_factory=session_factory,
        thread_id=thread_id,
        turn_id=first.turn_id,
        human_message_id=first.human_message_id,
        assistant_message_id=canonical_assistant_id,
        human_content="Canonical checkpoint question",
        assistant_message=AIMessage(
            content=[
                {"type": "reasoning", "reasoning": "CANONICAL_PRIVATE_REASONING"},
                {"type": "text", "text": "CANONICAL_CHECKPOINT_ANSWER"},
            ],
            additional_kwargs={"reasoning_content": "CANONICAL_PRIVATE_REASONING"},
        ),
    )
    async with session_factory() as session:
        stage_synthetic_chat_message(
            session,
            message_id=canonical_assistant_id,
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="SQL_UI_PROJECTION_ONLY",
            turn_id=first.turn_id,
            canonical_index=1,
            metadata_json={
                "checkpoint_id": canonical_ref.checkpoint_id,
            },
        )
        await session.commit()

    rogue_ref = await seed_rich_checkpoint_turn(
        checkpointer,
        session_factory=session_factory,
        thread_id=thread_id,
        turn_id=uuid4(),
        human_message_id=uuid4(),
        assistant_message_id=uuid4(),
        human_content="ROGUE_RAW_LATEST_QUESTION",
        assistant_message=AIMessage(content="ROGUE_RAW_LATEST_ANSWER"),
        checkpoint_ref=canonical_ref,
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            history,
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Production submit continuation"),
        )

    assert prepared.canonical_base == CanonicalRunBase.checkpoint(canonical_ref)
    assert prepared.canonical_base.checkpoint_ref != rogue_ref


async def test_prepare_new_run_never_falls_back_from_broken_task_selection(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    async with session_factory() as session:
        selection = await session.get(LlmTaskSelection, "agent_chat")
        if selection is None:
            selection = LlmTaskSelection(task_kind="agent_chat")
            session.add(selection)
        selection.provider_slug = "openai"
        selection.remote_model_id = "missing-selected-model"
        selection.reasoning_effort = None
        await session.commit()

        with pytest.raises(ConflictError, match="unavailable"):
            await ChatRunService(
                session,
                checkpoint_history_dependency(),
                settings=chat_run_settings(),
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=chat_submit_command(message="Never use an implicit fallback"),
            )


async def test_prepare_new_run_creates_human_message_and_prepared_run(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    selection = {
        "document_id": str(document_id),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }
    enriched_selection = {
        "document_id": selection["document_id"],
        "document_title": "Scoped document",
        "selected_text": selection["text"],
        "pages": selection["pages"],
    }
    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(),
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Explain the proof",
                **workspace_command_fields(
                    open_document_ids=(document_id,),
                    active_document_id=document_id,
                    page_by_document_id={document_id: 4},
                ),
                selections=selection_requests(selection),
            ),
        )
        await session.commit()
    message_id = prepared.human_message_id

    assert prepared.thread_id == thread_id
    assert prepared.canonical_base == CanonicalRunBase.initial()
    assert prepared.turn_id is not None
    assert prepared.context.project_id == project_id
    runtime_override = prepared.context.agent_runtime_override
    assert runtime_override.route_ref is None
    assert runtime_override.resolved_route is not None
    assert runtime_override.resolved_route.remote_model_id == "test-chat-model"
    assert runtime_override.resolved_route.base_url == "https://api.openai.com/v1"
    assert runtime_override.execution_ref is not None
    assert "test-chat-api-key" not in repr(runtime_override)
    assert prepared.context.current_pdf.to_metadata() == {
        "name": "Scoped document",
        "reference": "scoped.pdf",
        "document_id": str(document_id),
        "page": {"page_index": 3, "markdown_window": None},
    }
    assert prepared.replacement_plan is None
    assert len(prepared.agent_input["messages"]) == 2
    agent_message = prepared.agent_input["messages"][1]
    assert isinstance(agent_message, HumanMessage)
    assert agent_message.id == str(message_id)
    assert agent_message.content == "Explain the proof"

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread(thread_id)
        messages = await list_persisted_chat_messages(session, thread_id)
        workspace_state = (
            await repository.read_thread_workspace_state(thread)
            if thread is not None
            else None
        )
        submitted_anchor = await session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.message_id == message_id
            )
        )

    assert thread is not None
    assert thread.canonical_revision == 1

    assert thread is not None
    assert thread.title == "New chat"
    assert thread.metadata_json is not None
    assert workspace_state is not None
    assert workspace_state.open_document_ids == (document_id,)
    assert workspace_state.active_document_id == document_id
    assert workspace_state.page_by_document_id == {document_id: 4}
    assert "context_baseline" not in thread.metadata_json
    assert prepared.context.baseline.initial_current_pdf == prepared.context.current_pdf
    [baseline_snapshot] = prepared.context.baseline.project_document_snapshots
    assert baseline_snapshot.id == str(document_id)
    assert baseline_snapshot.title == "Scoped document"
    assert baseline_snapshot.status == "uploaded"
    assert [
        (message.id, message.role, chat_message_text_parts(message))
        for message in messages
    ] == [(message_id, ChatMessageRole.human, ("Explain the proof",))]
    assert messages[0].metadata_json == {
        "selections": [enriched_selection],
    }
    assert messages[0].turn_id == prepared.turn_id
    assert submitted_anchor is not None
    assert submitted_anchor.document_id == document_id
    assert submitted_anchor.selection_index == 0
    assert submitted_anchor.selected_text is None
    assert prepared.initial_title_request is None


async def test_initial_fallback_thread_captures_only_exact_chat_route(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    async with session_factory() as session:
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        thread.metadata_json = {
            CHAT_TITLE_SOURCE_METADATA_KEY: CHAT_TITLE_SOURCE_FALLBACK,
            "unrelated": {"preserved": True},
        }
        await session.commit()

    chat_route = ResolvedLlmRoute(
        provider_slug="openai",
        adapter_family="openai",
        remote_model_id="composer-selected-model",
        base_url="https://chat.test/v1",
        api_key_secret=ApiKeySecret("chat-key"),
    )

    async def resolve_route(_router, task_kind, **_kwargs):
        assert task_kind is LlmTaskKind.AGENT_CHAT
        return chat_route

    async def reject_title_resolution(*_args, **_kwargs):
        raise AssertionError("Chat preparation must not resolve a title route.")

    monkeypatch.setattr(LlmTaskRouter, "resolve_route", resolve_route)
    monkeypatch.setattr(
        LlmTaskRouter,
        "resolve_optional_selection_route",
        reject_title_resolution,
    )

    submitted = "  Explain the exact first message.\nKeep this line.  "
    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(),
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message=submitted),
        )

    request = prepared.initial_title_request
    assert request is not None
    assert request.message == submitted
    assert request.fallback_route == chat_route
    assert prepared.context.agent_runtime_override.resolved_route == chat_route


async def test_prepare_new_run_rolls_back_staged_workspace_on_context_resolution_failure(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()

    async def fail_after_workspace_staging(**kwargs: Any) -> None:
        thread = kwargs["thread"]
        assert "thread_workspace_state" in thread.metadata_json
        raise RuntimeError("injected context resolution failure")

    monkeypatch.setattr(
        chat_run_service_module,
        "_resolve_new_turn_context",
        fail_after_workspace_staging,
    )

    with pytest.raises(RuntimeError, match="injected context resolution failure"):
        async with session_factory() as session:
            await ChatRunService(
                session,
                checkpoint_history_dependency(),
                settings=chat_run_settings(),
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=chat_submit_command(message="Do not persist this turn"),
            )

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        messages = await list_persisted_chat_messages(session, thread_id)

    assert thread is not None
    assert thread.metadata_json is None
    assert messages == []


async def test_prepare_new_run_for_streaming_leaves_session_open(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()

    async with session_factory() as session:
        await ChatRunService(
            session,
            checkpoint_history_dependency(),
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Keep session usable"),
        )
        assert await session.scalar(text("select 1")) == 1


async def test_prepare_new_run_preserves_full_cross_document_and_repeated_order(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_a_id = await app_factory.create_project_with_document(
        title="Document A"
    )
    document_b_id = await app_factory.add_project_document(
        project_id,
        title="Document B",
        with_ocr=False,
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    document_ids = [
        document_b_id if selection_index % 3 == 1 else document_a_id
        for selection_index in range(32)
    ]
    selections = [
        _selection_for(document_id, text_value=f"selection {selection_index:02d}")
        for selection_index, document_id in enumerate(document_ids)
    ]
    expected_texts = [
        f"selection {selection_index:02d}" for selection_index in range(32)
    ]

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(),
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Compare", selections=selection_requests(*selections)
            ),
        )
        await session.commit()

    prompt = prepared.agent_input["messages"][0].content
    assert '<active_selections count="32">' in prompt
    assert prompt.index("selection 00") < prompt.index("selection 31")

    async with session_factory() as session:
        messages = await list_persisted_chat_messages(session, thread_id)
        anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor)
                    .where(DocumentChatAnchor.message_id == prepared.human_message_id)
                    .order_by(DocumentChatAnchor.selection_index.asc())
                )
            ).all()
        )

    human_messages = [
        message for message in messages if message.role == ChatMessageRole.human
    ]
    assert messages == human_messages
    assert human_messages[0].metadata_json is not None
    persisted_selections = human_messages[0].metadata_json["selections"]
    assert [item["selected_text"] for item in persisted_selections] == expected_texts
    assert [item["document_title"] for item in persisted_selections] == [
        "Document B" if document_id == document_b_id else "Document A"
        for document_id in document_ids
    ]
    assert [anchor.selection_index for anchor in anchors] == list(range(32))
    assert [anchor.document_id for anchor in anchors] == document_ids
    assert [anchor.selected_text for anchor in anchors] == [None] * len(expected_texts)


async def test_document_added_after_baseline_is_admitted_with_current_backend_title(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, initial_document_id = await app_factory.create_project_with_document(
        title="Initial document"
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        initial = await ChatRunService(
            session,
            checkpoint_history_dependency(),
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Create the baseline",
                **workspace_command_fields(
                    open_document_ids=(initial_document_id,),
                    active_document_id=initial_document_id,
                ),
            ),
        )
        stage_synthetic_chat_message(
            session,
            message_id=uuid4(),
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Baseline answer",
            turn_id=initial.turn_id,
            canonical_index=1,
        )
        await session.commit()

    initial_human = initial.agent_input["messages"][-1]
    assert isinstance(initial_human, HumanMessage)
    checkpoint_facts = CheckpointContextFacts.from_metadata(
        initial_human.response_metadata[CHECKPOINT_CONTEXT_FACTS_KEY]
    )

    later_document_id = await app_factory.add_project_document(
        project_id,
        title="  Later\nDocument  ",
        with_ocr=False,
    )
    later_selection = _selection_for(
        later_document_id,
        text_value="later selected text",
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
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
                message="Use the later document",
                selections=selection_requests(later_selection),
            ),
        )
        await session.commit()

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread_basic(thread_id)
        human = await ChatRepository(session).get_message(
            thread_id=thread_id,
            message_id=prepared.human_message_id,
        )
        messages = await list_persisted_chat_messages(session, thread_id)
        anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.message_id == prepared.human_message_id
                    )
                )
            ).all()
        )

    assert thread is not None
    assert thread.metadata_json is not None
    assert "context_baseline" not in thread.metadata_json
    baseline_ids = {
        snapshot.id for snapshot in prepared.context.baseline.project_document_snapshots
    }
    assert baseline_ids == {str(initial_document_id)}
    assert human is not None
    admitted_selection = {
        "document_id": later_selection["document_id"],
        "document_title": "Later Document",
        "selected_text": later_selection["text"],
        "pages": later_selection["pages"],
    }
    assert human.metadata_json == {
        "selections": [admitted_selection],
    }
    assert messages[-1] is human
    assert [message.role for message in messages] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
        ChatMessageRole.human,
    ]
    assert (
        "Document title: Later Document" in prepared.agent_input["messages"][0].content
    )
    assert [(anchor.document_id, anchor.selected_text) for anchor in anchors] == [
        (later_document_id, None)
    ]


async def test_new_turn_document_diff_has_history_independent_sql_work(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Budget: at most 12 SELECTs and 4 loaded messages for 0 or 100 old rows.

    Inputs vary only transcript length. The metrics are observed SQL SELECTs and ORM
    message loads, so an equivalent ledger implementation is allowed while a return
    to full-transcript loading fails deterministically.
    """

    async def prepare_after_history(history_size: int) -> tuple[int, int, list[str]]:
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
                payload=chat_submit_command(message="Create document ledger"),
            )
            stage_synthetic_chat_message(
                session,
                message_id=uuid4(),
                thread_id=thread_id,
                role=ChatMessageRole.ai,
                content="Initial answer",
                turn_id=initial.turn_id,
                canonical_index=1,
            )
            await session.commit()
        async with session_factory() as session:
            historical_messages = []
            for index in range(history_size):
                message_id = uuid4()
                historical_messages.append(
                    ChatMessage(
                        id=message_id,
                        thread_id=thread_id,
                        role=ChatMessageRole.ai,
                        **synthetic_chat_message_storage_fields(
                            message_id=message_id,
                            role=ChatMessageRole.ai,
                            content=f"historical row {index}",
                        ),
                        turn_id=initial.turn_id,
                    )
                )
            session.add_all(historical_messages)
            document = await session.get(Document, document_id)
            assert document is not None
            document.title = "Renamed.pdf"
            await session.commit()

        select_count = 0
        loaded_messages = 0
        engine = session_factory.kw["bind"]

        def count_selects(
            _connection: object,
            _cursor: object,
            statement: str,
            _parameters: object,
            _context: object,
            _executemany: object,
        ) -> None:
            nonlocal select_count
            if statement.lstrip().upper().startswith("SELECT"):
                select_count += 1

        def count_message_loads(_message: ChatMessage, _context: object) -> None:
            nonlocal loaded_messages
            loaded_messages += 1

        event.listen(engine.sync_engine, "before_cursor_execute", count_selects)
        event.listen(ChatMessage, "load", count_message_loads)
        try:
            async with session_factory() as session:
                prepared = await ChatRunService(
                    session,
                    checkpoint_history_dependency(
                        checkpoint_history=_FakeCheckpointHistory()
                    ),
                    settings=chat_run_settings(),
                ).prepare_new_run_for_streaming(
                    thread_id=thread_id,
                    payload=chat_submit_command(message="Notice the rename"),
                )
                await session.commit()
        finally:
            event.remove(engine.sync_engine, "before_cursor_execute", count_selects)
            event.remove(ChatMessage, "load", count_message_loads)

        prompt = str(prepared.agent_input["messages"][0].content)
        changed_titles = ["Renamed.pdf"] if "Renamed.pdf" in prompt else []
        return select_count, loaded_messages, changed_titles

    short_work = await prepare_after_history(0)
    long_work = await prepare_after_history(100)

    assert short_work[0] <= 12
    assert long_work[0] == short_work[0]
    assert short_work[1] <= 4
    assert long_work[1] == short_work[1]
    assert short_work[2] == long_work[2] == ["Renamed.pdf"]

    original_prepare = ChatRunService.prepare_new_run_for_streaming

    async def full_history_regression(
        service: ChatRunService,
        *,
        thread_id: UUID,
        payload: ChatSubmitCommand,
    ) -> PreparedChatRun:
        await list_persisted_chat_messages(service.repository.session, thread_id)
        return await original_prepare(
            service,
            thread_id=thread_id,
            payload=payload,
        )

    monkeypatch.setattr(
        ChatRunService,
        "prepare_new_run_for_streaming",
        full_history_regression,
    )
    mutated_work = await prepare_after_history(100)
    assert mutated_work[1] > 4


async def test_foreign_later_selection_rejects_complete_run_without_side_effects(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, foreign_document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    selections = [
        _selection_for(document_id, text_value="valid first"),
        _selection_for(foreign_document_id, text_value="foreign second"),
    ]

    async with session_factory() as session:
        with pytest.raises(ChatSelectionContextInvalidError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(),
                settings=chat_run_settings(),
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=chat_submit_command(
                    message="Reject all",
                    selections=selection_requests(*selections),
                ),
            )
    async with session_factory() as session:
        messages = await list_persisted_chat_messages(session, thread_id)
        anchors = list((await session.scalars(select(DocumentChatAnchor))).all())
    assert messages == []
    assert anchors == []


async def test_invalid_run_workspace_admits_neither_workspace_nor_human_turn(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, foreign_document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.update_thread_workspace_state(
            thread_id,
            open_document_ids=[document_id],
            active_document_id=document_id,
            page_by_document_id={document_id: 1},
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(ChatWorkspaceStateInvalidError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(),
                settings=chat_run_settings(),
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=chat_submit_command(
                    message="Do not admit",
                    **workspace_command_fields(
                        open_document_ids=(foreign_document_id,),
                        active_document_id=foreign_document_id,
                        page_by_document_id={foreign_document_id: 3},
                    ),
                ),
            )

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        workspace_state = await repository.read_thread_workspace_state(thread)
        messages = await list_persisted_chat_messages(session, thread_id)

    assert workspace_state.open_document_ids == (document_id,)
    assert workspace_state.active_document_id == document_id
    assert workspace_state.page_by_document_id == {document_id: 1}
    assert messages == []


async def test_prepare_new_run_persists_compact_selection_anchors(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    selection = {
        "document_id": str(document_id),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }
    expected_selection = {
        "document_id": str(document_id),
        "document_title": "Scoped document",
        "selected_text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }
    second_selection = {
        **selection,
        "text": "second selected text",
    }
    expected_second_selection = {
        **expected_selection,
        "selected_text": "second selected text",
    }
    async with session_factory() as session:
        await ChatRunService(
            session,
            checkpoint_history_dependency(),
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Explain the proof",
                selections=[
                    _admit_public_submit_selection(selection),
                    _admit_public_submit_selection(second_selection),
                ],
            ),
        )
        await session.commit()

    async with session_factory() as session:
        messages = await list_persisted_chat_messages(session, thread_id)

    assert messages[0].metadata_json == {
        "selections": [expected_selection, expected_second_selection],
    }
