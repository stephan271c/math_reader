from __future__ import annotations

import logging
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError
from sqlalchemy import event, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.runs.service as chat_run_service_module
import app.chat.runs.turn_context as chat_turn_context_module
import app.chat.repository as chat_repository_module
from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.agent.runtime_config import PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID
from app.chat.context.selection_types import ChatSelectionSnapshot
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatSelectionContextInvalidError,
    ChatWorkspaceStateInvalidError,
    ThreadNotFoundError,
)
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.runs.replacement import apply_replacement_plan
from app.chat.runs.commands import ExplicitEditSelections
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
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import (
    chat_edit_command,
    chat_regenerate_command,
    chat_submit_command,
    chat_workspace_input,
    checkpoint_history_dependency,
    empty_workspace_state_payload,
    selection_requests,
)
from tests.app.chat_run_service_helpers import (
    _FakeCheckpointHistory,
    _fail_list_messages,
)
from tests.app.chat_agent_helpers import _prepared_pdf_chat_context
from tests.app.chat_selection_helpers import admitted_chat_selection
from tests.app.observability.logging_helpers import capture_app_logger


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
    request = ChatStreamRequest.model_validate(
        {
            "id": str(uuid4()),
            "trigger": "submit-message",
            "message": {
                "id": str(uuid4()),
                "role": "user",
                "parts": [{"type": "text", "text": "question"}],
            },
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
    snapshot = admitted_chat_selection(
        {
            "document_id": str(uuid4()),
            "text": "Selected",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                }
            ],
        }
    )
    caller_selections = [snapshot]
    context = _prepared_pdf_chat_context(
        project_id=uuid4(),
        selections=caller_selections,
    )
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
    caller_selections.clear()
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
    assert second_input["messages"][0] is owned_system
    assert second_input["messages"][1] is owned_human
    assert second_input["messages"][1].content == [
        {"type": "text", "text": "Consumer mutation"}
    ]
    assert human_message.content == [{"type": "text", "text": "Caller human mutation"}]
    second_context = prepared.context
    assert second_context is first_context
    assert second_context.selections == (snapshot,)
    assert second_context.selections[0].text == "Selected"
    assert second_context.baseline.initial_current_pdf.name is None


@pytest.mark.parametrize("operation", ["new", "edit", "regenerate"])
async def test_run_preparers_share_thread_not_found_boundary(
    session_factory: async_sessionmaker[AsyncSession],
    operation: str,
) -> None:
    missing_thread_id = uuid4()
    service: ChatRunService
    async with session_factory() as session:
        service = ChatRunService(session, checkpoint_history_dependency())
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


async def test_runtime_api_key_is_process_local_not_conversation_data(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    secret = "sentinel-runtime-api-key"

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Question",
                agent_runtime_override=AgentRuntimeOverride(api_key=secret),
            ),
        )
        await session.commit()

    assert prepared.context.agent_runtime_override.api_key == secret
    assert secret not in repr(prepared)
    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        messages = await ChatRepository(session).list_messages(thread_id)
    assert thread is not None
    assert secret not in repr(thread.metadata_json)
    assert all(secret not in message.content for message in messages)
    assert all(secret not in repr(message.metadata_json) for message in messages)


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


@pytest.mark.parametrize(
    "selection_patch",
    [
        {"pages": []},
        {"pages": [{"page_index": 0, "rects": []}]},
        {"pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 1, "y1": 4}]}]},
        {
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": float("nan"), "y0": 2, "x1": 3, "y1": 4}],
                }
            ]
        },
        {
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": True, "y0": 2, "x1": 3, "y1": 4}],
                }
            ]
        },
        {
            "pages": [
                {
                    "page_index": "0",
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ]
        },
        {
            "pages": [
                {
                    "page_index": 0.0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ]
        },
        {
            "pages": [
                {
                    "page_index": True,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ]
        },
        {
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": "1", "y0": 2, "x1": 3, "y1": 4}],
                }
            ]
        },
        {"text": " \n\t "},
        {"source_offsets": {"start": "1", "end": 4}},
        {"source_offsets": {"start": 4, "end": 1}},
        {"sentence_indices": ["1"]},
        {"sentence_indices": [-1]},
    ],
)
def test_public_submit_request_rejects_invalid_selection_collection_member(
    selection_patch: dict[str, object],
) -> None:
    selection = _valid_chat_selection() | selection_patch

    with pytest.raises(ValidationError):
        _admit_public_submit_selection(selection)


@pytest.mark.parametrize(
    "selection_expansion",
    [
        {
            "original_offsets": {"start": None, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": -1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": True, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": None, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": -8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": False},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 9, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [False],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [-1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
            "unexpected": "field",
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": float("inf"),
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": float("nan"),
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": True,
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": "0.5",
            "expanded_statement_indices": [1],
        },
        {
            "original_offsets": {"start": 1, "end": 5},
            "expanded_offsets": {"start": 1, "end": 8},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
            "expanded_statement_names": None,
        },
    ],
)
def test_public_submit_request_rejects_invalid_selection_expansion(
    selection_expansion: dict[str, object],
) -> None:
    selection = _valid_chat_selection() | {
        "selection_expansion": selection_expansion,
    }

    with pytest.raises(ValidationError):
        _admit_public_submit_selection(selection)


def test_public_submit_request_preserves_resolved_selection_fields() -> None:
    selection = _valid_chat_selection() | {
        "source_offsets": {"start": 1, "end": 14},
        "sentence_indices": [0, 2],
        "selection_expansion": {
            "original_offsets": {"start": 1, "end": 14},
            "expanded_offsets": {"start": 1, "end": 22},
            "threshold": 0.5,
            "expanded_statement_indices": [1, 2],
            "expanded_statement_names": ["Theorem 1"],
        },
    }

    admitted_selection = _admit_public_submit_selection(selection)
    snapshot = admitted_chat_selection(admitted_selection)

    assert snapshot.source_offsets is not None
    assert snapshot.source_offsets.to_metadata() == {
        "start": 1,
        "end": 14,
    }
    assert snapshot.sentence_indices == (0, 2)
    assert snapshot.selection_expansion is not None
    assert snapshot.selection_expansion.to_metadata() == {
        "original_offsets": {"start": 1, "end": 14},
        "expanded_offsets": {"start": 1, "end": 22},
        "threshold": 0.5,
        "expanded_statement_indices": [1, 2],
        "expanded_statement_names": ["Theorem 1"],
    }


async def test_null_only_offsets_persist_as_null_and_survive_edit_regeneration(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    null_offsets = {"start": None, "end": None}
    selection = _selection_for(document_id, text_value="offset-free selection") | {
        "source_offsets": null_offsets
    }
    checkpoint_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        admitted = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="original question", selections=selection_requests(selection)
            ),
        )
        await session.commit()

    async with session_factory() as session:
        message = await session.get(ChatMessage, admitted.human_message_id)
        anchor = await session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.message_id == admitted.human_message_id
            )
        )

    assert message is not None
    assert message.metadata_json is not None
    assert message.metadata_json["selections"][0]["source_offsets"] == null_offsets
    assert anchor is not None
    assert anchor.source_offsets_json is None

    async with session_factory() as session:
        edited = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=admitted.human_message_id,
            payload=chat_edit_command(
                message="edited question",
                selection_intent=ExplicitEditSelections(selection_requests(selection)),
            ),
        )
        await apply_replacement_plan(
            repository=ChatRepository(session),
            thread_id=thread_id,
            replacement_plan=edited.replacement_plan,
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
        ).prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=admitted.human_message_id,
            payload=chat_regenerate_command(),
        )

    assert edited_message is not None
    assert edited_message.metadata_json is not None
    assert (
        edited_message.metadata_json["selections"][0]["source_offsets"] == null_offsets
    )
    assert edited_anchor is not None
    assert edited_anchor.source_offsets_json is None
    regenerated_offsets = regenerated.context.selections[0].source_offsets
    assert regenerated_offsets is not None
    assert regenerated_offsets.to_metadata() == null_offsets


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
        before_human_checkpoint_id="canonical-assistant-checkpoint"
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="follow-up"),
        )

    assert prepared.canonical_base.kind == CanonicalRunBaseKind.CHECKPOINT
    assert (
        prepared.canonical_base.checkpoint_ref == checkpoint_history.resolved_head_ref
    )


async def test_prepare_new_run_creates_human_message_and_prepared_run(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    message_id = uuid4()
    selection = {
        "document_id": str(document_id),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }
    enriched_selection = {
        **selection,
        "document_title": "Scoped document",
    }
    admission_calls: list[object] = []
    admit_chat_selections = chat_run_service_module.admit_chat_selections
    workspace_admissions: list[object] = []
    context_workspace_states: list[object] = []
    workspace_state_from_input = chat_repository_module.workspace_state_from_input
    resolve_new_turn_context = chat_run_service_module._resolve_new_turn_context

    def count_workspace_admission(**kwargs: Any):
        workspace_state = workspace_state_from_input(**kwargs)
        workspace_admissions.append(workspace_state)
        return workspace_state

    async def record_context_workspace(**kwargs: Any):
        context_workspace_states.append(kwargs["workspace_state"])
        return await resolve_new_turn_context(**kwargs)

    monkeypatch.setattr(
        chat_repository_module,
        "workspace_state_from_input",
        count_workspace_admission,
    )
    monkeypatch.setattr(
        chat_run_service_module,
        "_resolve_new_turn_context",
        record_context_workspace,
    )

    async def count_admission(**kwargs: Any) -> tuple[ChatSelectionSnapshot, ...]:
        admission_calls.append(kwargs["requests"])
        return await admit_chat_selections(**kwargs)

    monkeypatch.setattr(
        chat_run_service_module,
        "admit_chat_selections",
        count_admission,
    )

    async def fail_fresh_anchor_lookup(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("new-message anchors must use insert semantics")

    async def fail_fresh_context_delete(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("new-message context must use insert semantics")

    monkeypatch.setattr(
        DocumentChatAnchorRepository,
        "list_submitted_selection_anchors_for_message",
        fail_fresh_anchor_lookup,
    )
    monkeypatch.setattr(
        ChatRepository,
        "replace_context_messages_for_human",
        fail_fresh_context_delete,
    )

    statements: list[str] = []
    flushes: list[None] = []
    preparation_events: list[str] = []
    engine = session_factory.kw["bind"]

    resolve_mentions = chat_turn_context_module.mentioned_statements_for_current_pdf

    async def track_mentioned_statement_read(**kwargs: Any):
        result = await resolve_mentions(**kwargs)
        preparation_events.append("mentioned_statements_read")
        return result

    monkeypatch.setattr(
        chat_turn_context_module,
        "mentioned_statements_for_current_pdf",
        track_mentioned_statement_read,
    )
    get_latest_reading_position = ChatRepository.get_latest_reading_position_context

    async def track_reading_position_read(
        self: ChatRepository,
        queried_thread_id: UUID,
    ):
        result = await get_latest_reading_position(self, queried_thread_id)
        preparation_events.append("reading_position_read")
        return result

    monkeypatch.setattr(
        ChatRepository,
        "get_latest_reading_position_context",
        track_reading_position_read,
    )

    def capture_sql(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: object,
    ) -> None:
        normalized = " ".join(statement.split())
        statements.append(normalized)
        if "UPDATE chat_threads" in normalized:
            preparation_events.append("thread_update")

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        async with session_factory() as session:
            event.listen(
                session.sync_session,
                "after_flush",
                lambda *_args: flushes.append(None),
            )
            prepared = await ChatRunService(
                session, checkpoint_history_dependency()
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=chat_submit_command(
                    message="Explain the proof",
                    message_id=message_id,
                    workspace_state=chat_workspace_input(
                        open_document_ids=(document_id,),
                        active_document_id=document_id,
                        page_by_document_id={document_id: 4},
                    ),
                    selections=selection_requests(selection),
                ),
            )
            await session.commit()
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    assert prepared.thread_id == thread_id
    assert len(admission_calls) == 1
    assert len(workspace_admissions) == 1
    assert context_workspace_states == [workspace_admissions[0]]
    assert context_workspace_states[0] is workspace_admissions[0]
    thread_updates = [
        statement for statement in statements if "UPDATE chat_threads" in statement
    ]
    assert len(flushes) == 1
    assert len(thread_updates) == 1
    assert all("metadata_json" in statement for statement in thread_updates)
    assert preparation_events == [
        "mentioned_statements_read",
        "reading_position_read",
        "thread_update",
    ]
    assert prepared.canonical_base == CanonicalRunBase.initial()
    assert prepared.turn_id is not None
    assert prepared.context.project_id == project_id
    assert [selection.to_metadata() for selection in prepared.context.selections] == [
        enriched_selection
    ]
    assert prepared.context.current_pdf.to_metadata() == {
        "name": "Scoped document",
        "document_id": str(document_id),
        "page": {"page_index": 3, "markdown_window": None},
    }
    assert prepared.replacement_plan is None
    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "You are an expert assistant" in prepared.agent_input["messages"][0].content
    assert (
        '<active_selections count="1">' in prepared.agent_input["messages"][0].content
    )
    agent_message = prepared.agent_input["messages"][1]
    assert isinstance(agent_message, HumanMessage)
    assert agent_message.id == str(message_id)
    assert agent_message.content == "Explain the proof"

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread(thread_id)
        messages = await repository.list_messages(thread_id)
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
    assert thread.title == "New chat"
    assert thread.metadata_json is not None
    assert workspace_state is not None
    assert workspace_state.open_document_ids == (document_id,)
    assert workspace_state.active_document_id == document_id
    assert workspace_state.page_by_document_id == {document_id: 4}
    baseline = thread.metadata_json["context_baseline"]
    assert baseline["schemaVersion"] == 3
    assert baseline["initialCurrentPdf"] == prepared.context.current_pdf.to_metadata()
    assert "projectDocuments" not in baseline
    assert "projectDocumentIds" not in baseline
    assert baseline["projectDocumentSnapshots"][0]["id"] == str(document_id)
    assert baseline["projectDocumentSnapshots"][0]["title"] == "Scoped document"
    assert baseline["projectDocumentSnapshots"][0]["status"] == "uploaded"
    assert "has_ocr" not in baseline["projectDocumentSnapshots"][0]
    assert [(message.role, message.content) for message in messages] == [
        (
            ChatMessageRole.context,
            f'<active_selections count="1">\n  <selection index="0">\n'
            f"    Document id: {document_id}\n"
            "    Document title: Scoped document\n"
            "    Pages: 1\n"
            "    Text:\n"
            "      selected text\n"
            "  </selection>\n"
            "</active_selections>",
        ),
        (ChatMessageRole.human, "Explain the proof"),
    ]
    assert [(message.id, message.role) for message in messages] == [
        (messages[0].id, ChatMessageRole.context),
        (message_id, ChatMessageRole.human),
    ]
    assert messages[0].metadata_json is None
    assert messages[0].is_generated_context is True
    assert messages[0].context_event == "active_selections"
    assert UUID(str(messages[0].context_human_message_id)) == message_id
    assert messages[1].metadata_json == {
        "message_schema_version": 1,
        "selections": [enriched_selection],
    }
    assert messages[1].turn_id == prepared.turn_id
    assert submitted_anchor is not None
    assert submitted_anchor.document_id == document_id
    assert submitted_anchor.selection_index == 0
    assert submitted_anchor.selected_text == "selected text"


async def test_prepare_new_run_rolls_back_staged_workspace_on_context_resolution_failure(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    flushes: list[None] = []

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
            event.listen(
                session.sync_session,
                "after_flush",
                lambda *_args: flushes.append(None),
            )
            await ChatRunService(
                session,
                checkpoint_history_dependency(),
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=chat_submit_command(message="Do not persist this turn"),
            )

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        messages = await repository.list_messages(thread_id)

    assert flushes == []
    assert thread is not None
    assert thread.metadata_json is None
    assert messages == []


async def test_later_submit_edit_and_regenerate_use_only_final_commit_flush(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpoint_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        first = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="first question"),
        )
        await session.commit()

    async with session_factory() as session:
        await ChatRepository(session).create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="first answer",
            turn_id=first.turn_id,
        )
        await session.commit()

    later_flushes: list[None] = []
    async with session_factory() as session:
        event.listen(
            session.sync_session,
            "after_flush",
            lambda *_args: later_flushes.append(None),
        )
        later = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="follow-up"),
        )
        await session.commit()

    assert len(later_flushes) == 1

    edit_flushes: list[None] = []
    async with session_factory() as session:
        event.listen(
            session.sync_session,
            "after_flush",
            lambda *_args: edit_flushes.append(None),
        )
        await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=later.human_message_id,
            payload=chat_edit_command(message="edited follow-up"),
        )
        await session.commit()

    assert len(edit_flushes) == 1

    regenerate_flushes: list[None] = []
    async with session_factory() as session:
        event.listen(
            session.sync_session,
            "after_flush",
            lambda *_args: regenerate_flushes.append(None),
        )
        await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=later.human_message_id,
            payload=chat_regenerate_command(),
        )
        await session.commit()

    assert regenerate_flushes == []


async def test_prepare_new_run_for_streaming_leaves_session_open(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()

    async with session_factory() as session:
        await ChatRunService(
            session, checkpoint_history_dependency()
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
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Compare", selections=selection_requests(*selections)
            ),
        )
        await session.commit()

    assert [item.text for item in prepared.context.selections] == expected_texts
    assert [item.document_title for item in prepared.context.selections] == [
        "Document B" if document_id == document_b_id else "Document A"
        for document_id in document_ids
    ]
    prompt = prepared.agent_input["messages"][0].content
    assert '<active_selections count="32">' in prompt
    assert prompt.index("selection 00") < prompt.index("selection 31")

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
        anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor)
                    .where(DocumentChatAnchor.message_id == prepared.human_message_id)
                    .order_by(DocumentChatAnchor.selection_index.asc())
                )
            ).all()
        )

    context_messages = [
        message for message in messages if message.role == ChatMessageRole.context
    ]
    human_messages = [
        message for message in messages if message.role == ChatMessageRole.human
    ]
    assert [message.context_event for message in context_messages] == [
        "active_selections"
    ]
    assert context_messages[0].metadata_json is None
    assert human_messages[0].metadata_json == {
        "message_schema_version": 1,
        "selections": [
            selection.to_metadata() for selection in prepared.context.selections
        ],
    }
    assert [anchor.selection_index for anchor in anchors] == list(range(32))
    assert [anchor.document_id for anchor in anchors] == document_ids
    assert [anchor.selected_text for anchor in anchors] == expected_texts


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
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Create the baseline",
                workspace_state=chat_workspace_input(
                    open_document_ids=(initial_document_id,),
                    active_document_id=initial_document_id,
                ),
            ),
        )
        await ChatRepository(session).create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Baseline answer",
            turn_id=initial.turn_id,
        )
        await session.commit()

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
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Use the later document",
                selections=selection_requests(later_selection),
            ),
        )
        await session.commit()

    admitted = prepared.context.selections[0]
    assert admitted.document_title == "Later Document"
    assert admitted.to_metadata() == {
        **later_selection,
        "document_title": "Later Document",
    }

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread_basic(thread_id)
        human = await ChatRepository(session).get_message(
            thread_id=thread_id,
            message_id=prepared.human_message_id,
        )
        messages = await ChatRepository(session).list_messages(thread_id)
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
    baseline_ids = {
        snapshot["id"]
        for snapshot in thread.metadata_json["context_baseline"][
            "projectDocumentSnapshots"
        ]
    }
    assert baseline_ids == {str(initial_document_id)}
    assert human is not None
    assert human.metadata_json == {
        "message_schema_version": 1,
        "selections": [admitted.to_metadata()],
    }
    active_context = next(
        message
        for message in messages
        if message.context_human_message_id == prepared.human_message_id
        and message.context_event == "active_selections"
    )
    assert active_context.metadata_json is None
    assert "Document title: Later Document" in active_context.content
    assert [(anchor.document_id, anchor.selected_text) for anchor in anchors] == [
        (later_document_id, "later selected text")
    ]


async def test_new_turn_document_diff_uses_bounded_ledger_with_long_history(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Original.pdf"
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        initial = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Create bounded document state"),
        )
        await ChatRepository(session).create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Initial answer",
            turn_id=initial.turn_id,
        )
        await session.commit()

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread_basic(thread_id)
        assert thread is not None and isinstance(thread.metadata_json, dict)
        ledger = thread.metadata_json["project_document_snapshot_ledger"]
        assert isinstance(ledger, dict)
        snapshots = ledger["snapshots"]
        assert isinstance(snapshots, list) and len(snapshots) == 1
        snapshot_metadata = snapshots[0]
        assert isinstance(snapshot_metadata, dict)
        session.add_all(
            [
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content=f"historical document change {index}",
                    metadata_json={
                        "project_document_events": [
                            {
                                "snapshot": dict(snapshot_metadata),
                                "model_status": "no_ocr_markdown",
                            }
                        ]
                    },
                    turn_id=initial.turn_id,
                    is_generated_context=True,
                    context_event="project_document_changed",
                    context_human_message_id=initial.human_message_id,
                )
                for index in range(100)
            ]
        )
        document = await session.get(Document, document_id)
        assert document is not None
        document.title = "Renamed.pdf"
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Notice the rename"),
        )
        await session.commit()

    async with session_factory() as session:
        records = await ChatRepository(
            session
        ).list_project_document_context_for_human_turn(
            thread_id=thread_id,
            human_message_id=prepared.human_message_id,
            turn_id=prepared.turn_id,
        )
        historical_count = await session.scalar(
            select(func.count())
            .select_from(ChatMessage)
            .where(ChatMessage.content.like("historical document change %"))
        )
        thread = await ChatRepository(session).get_thread_basic(thread_id)

    assert [record.event for record in records] == ["project_document_changed"]
    assert records[0].snapshot.project_document_events[0].snapshot.title == (
        "Renamed.pdf"
    )
    assert historical_count == 100
    assert thread is not None and isinstance(thread.metadata_json, dict)
    assert (
        thread.metadata_json["project_document_snapshot_ledger"]["snapshots"][0][
            "title"
        ]
        == "Renamed.pdf"
    )


async def test_foreign_later_selection_rejects_complete_run_without_side_effects(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, foreign_document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    message_id = uuid4()
    selections = [
        {
            **_selection_for(document_id, text_value="valid first"),
            "debug_metrics": {"selected_line_count": 1},
        },
        {
            **_selection_for(foreign_document_id, text_value="foreign second"),
            "debug_metrics": {"selected_line_count": 2},
        },
    ]

    with caplog.at_level(logging.INFO, logger=chat_run_service_module.__name__):
        async with session_factory() as session:
            with pytest.raises(ChatSelectionContextInvalidError):
                await ChatRunService(
                    session, checkpoint_history_dependency()
                ).prepare_new_run_for_streaming(
                    thread_id=thread_id,
                    payload=chat_submit_command(
                        message="Reject all",
                        message_id=message_id,
                        selections=selection_requests(*selections),
                    ),
                )

    assert not any(
        record.message == "selection_debug_metrics" for record in caplog.records
    )
    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
        anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.message_id == message_id
                    )
                )
            ).all()
        )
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
                session, checkpoint_history_dependency()
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=chat_submit_command(
                    message="Do not admit",
                    workspace_state=chat_workspace_input(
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
        messages = await repository.list_messages(thread_id)

    assert workspace_state.open_document_ids == (document_id,)
    assert workspace_state.active_document_id == document_id
    assert workspace_state.page_by_document_id == {document_id: 1}
    assert messages == []


async def test_prepare_new_run_logs_and_strips_selection_debug_metrics(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    message_id = uuid4()
    selection = {
        "document_id": str(document_id),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
        "debug_metrics": {
            "resolution_method": "alignment",
            "final_resolution_method": "alignment_statement_expanded",
            "text_match_score": 0.95,
            "raw_text_length": 13,
            "selected_page_indices": [0],
            "partial_line_expanded": True,
            "unknown_field": "ignored",
            "fell_back_to_raw": "false",
            "resolved_text_length": -1,
            "partial_line_expansion_count": True,
            "expanded_statement_indices": list(range(101)),
        },
    }
    expected_selection = {
        "document_id": str(document_id),
        "document_title": "Scoped document",
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }
    second_selection = {
        **selection,
        "text": "second selected text",
        "debug_metrics": {"selected_line_count": 3},
    }
    expected_second_selection = {
        **expected_selection,
        "text": "second selected text",
    }
    with capture_app_logger(
        caplog,
        logging.INFO,
        chat_run_service_module.__name__,
    ):
        async with session_factory() as session:
            prepared = await ChatRunService(
                session, checkpoint_history_dependency()
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=chat_submit_command(
                    message="Explain the proof",
                    message_id=message_id,
                    workspace_state=chat_workspace_input(),
                    selections=[
                        _admit_public_submit_selection(selection),
                        _admit_public_submit_selection(second_selection),
                    ],
                ),
            )
            await session.commit()

    assert [snapshot.to_metadata() for snapshot in prepared.context.selections] == [
        expected_selection,
        expected_second_selection,
    ]
    assert "debug_metrics" not in prepared.agent_input["messages"][0].content

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)

    assert messages[0].metadata_json is None
    assert messages[1].metadata_json == {
        "message_schema_version": 1,
        "selections": [expected_selection, expected_second_selection],
    }

    records = [
        record
        for record in caplog.records
        if record.message == "selection_debug_metrics"
    ]
    assert len(records) == 2
    logged = records[0].selection_debug_metrics
    assert logged["thread_id"] == str(thread_id)
    assert logged["human_message_id"] == str(message_id)
    assert logged["selection_count"] == 2
    assert logged["selection_index"] == 0
    assert logged["document_id"] == str(document_id)
    assert logged["metrics"] == {
        "resolution_method": "alignment",
        "final_resolution_method": "alignment_statement_expanded",
        "text_match_score": 0.95,
        "raw_text_length": 13,
        "selected_page_indices": [0],
        "partial_line_expanded": True,
    }
    assert records[1].selection_debug_metrics == {
        "thread_id": str(thread_id),
        "human_message_id": str(message_id),
        "selection_count": 2,
        "selection_index": 1,
        "document_id": str(document_id),
        "metrics": {"selected_line_count": 3},
    }


async def test_prepare_new_run_does_not_load_full_message_list(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    monkeypatch.setattr(ChatRepository, "list_messages", _fail_list_messages)

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Explain without full load",
            ),
        )

    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    human_message = prepared.agent_input["messages"][1]
    assert isinstance(human_message, HumanMessage)
    assert human_message.id is not None
    assert human_message.content == "Explain without full load"
