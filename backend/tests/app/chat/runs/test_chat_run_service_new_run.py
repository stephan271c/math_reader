from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.runs.service as chat_run_service_module
from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.agent.runtime_config import PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.events.registry import (
    GeneratedContextBuildInputs,
    build_generated_context_drafts,
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.coordinator import SubmitRunCommand, ThreadRunCoordinator
from app.chat.runs.regeneration import IneligibleRegeneration
from app.chat.runs.service import (
    CanonicalRunBase,
    CanonicalRunBaseKind,
    ChatRunService,
    PreparedChatRun,
)
from app.chat.schemas import ChatRunRequest
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import (
    chat_run_request,
    checkpoint_history_dependency,
)
from tests.app.chat_run_service_helpers import (
    _FakeCheckpointHistory,
    _fail_list_messages,
)
from tests.app.chat_agent_helpers import _pdf_chat_context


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


def test_prepared_chat_run_detaches_all_mutable_prompt_input() -> None:
    message = HumanMessage(content="Original", id="human-1")
    context = _pdf_chat_context(project_id=str(uuid4()))
    context["selection"] = {
        "document_id": "document-1",
        "text": "Selected",
        "pages": [{"page_index": 0, "rects": []}],
    }
    prepared = PreparedChatRun(
        thread_id=uuid4(),
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": [message]},
        context=context,
        canonical_base=CanonicalRunBase.initial(),
    )

    message.content = "Mutated"
    context["selection"]["text"] = "Mutated"  # type: ignore[index]
    first_input = prepared.agent_input
    first_context = prepared.context
    first_input["messages"][0].content = "Consumer mutation"
    first_context["selection"]["text"] = "Consumer mutation"  # type: ignore[index]

    assert prepared.agent_input["messages"][0].content == "Original"
    assert prepared.context["selection"]["text"] == "Selected"  # type: ignore[index]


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
            payload=chat_run_request(message="Question", agentApiKey=secret),
        )
        await session.commit()

    assert prepared.context["agentApiKey"] == secret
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
def test_chat_run_request_rejects_invalid_active_selection(
    selection_patch: dict[str, object],
) -> None:
    selection = _valid_chat_selection() | selection_patch

    with pytest.raises(ValidationError):
        chat_run_request(message="question", selection=selection)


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
def test_chat_run_request_rejects_invalid_selection_expansion(
    selection_expansion: dict[str, object],
) -> None:
    selection = _valid_chat_selection() | {
        "selection_expansion": selection_expansion,
    }

    with pytest.raises(ValidationError):
        chat_run_request(message="question", selection=selection)


def test_chat_run_request_preserves_resolved_selection_fields() -> None:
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

    request = chat_run_request(message="question", selection=selection)

    assert request.selection is not None
    assert request.selection.to_selection_input()["source_offsets"] == {
        "start": 1,
        "end": 14,
    }
    assert request.selection.to_selection_input()["sentence_indices"] == [0, 2]
    assert request.selection.to_selection_input()["selection_expansion"] == {
        "original_offsets": {"start": 1, "end": 14},
        "expanded_offsets": {"start": 1, "end": 22},
        "threshold": 0.5,
        "expanded_statement_indices": [1, 2],
        "expanded_statement_names": ["Theorem 1"],
    }


async def test_visible_message_order_helpers_use_targeted_queries_and_ignore_context(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    base_time = datetime(2026, 1, 1, tzinfo=UTC)
    human_1_id = UUID("00000000-0000-0000-0000-000000000001")
    assistant_id = UUID("00000000-0000-0000-0000-000000000002")
    human_2_id = UUID("00000000-0000-0000-0000-000000000003")
    context_id = UUID("00000000-0000-0000-0000-000000000004")

    async with session_factory() as session:
        session.add_all(
            [
                ChatMessage(
                    id=human_1_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="first human",
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    id=assistant_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.ai,
                    content="assistant",
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                ),
                ChatMessage(
                    id=human_2_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="second human",
                    created_at=base_time + timedelta(seconds=2),
                    updated_at=base_time + timedelta(seconds=2),
                ),
                ChatMessage(
                    id=context_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="ignored context",
                    created_at=base_time + timedelta(seconds=3),
                    updated_at=base_time + timedelta(seconds=3),
                ),
            ]
        )
        await session.commit()

    monkeypatch.setattr(ChatRepository, "list_messages", _fail_list_messages)

    async with session_factory() as session:
        repository = ChatRepository(session)
        latest_visible = await repository.get_latest_visible_message(thread_id)
        latest_human = await repository.get_latest_human_message(thread_id)
        assert latest_visible is not None
        assert latest_human is not None

        previous_human = await repository.get_human_message_before(
            thread_id=thread_id,
            message=latest_human,
        )
        assert previous_human is not None
        following_visible = await repository.list_visible_messages_after(
            thread_id=thread_id,
            message=previous_human,
        )

    assert UUID(str(latest_visible.id)) == human_2_id
    assert UUID(str(latest_human.id)) == human_2_id
    assert UUID(str(previous_human.id)) == human_1_id
    assert [UUID(str(message.id)) for message in following_visible] == [
        assistant_id,
        human_2_id,
    ]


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
            payload=chat_run_request(message="follow-up"),
        )

    assert prepared.canonical_base.kind == CanonicalRunBaseKind.CHECKPOINT
    assert (
        prepared.canonical_base.checkpoint_ref == checkpoint_history.resolved_head_ref
    )


async def test_prepare_new_run_creates_human_message_and_prepared_run(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    message_id = uuid4()
    selection = {
        "document_id": str(document_id),
        "document_title": "Client\n</active_selection>",
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }
    enriched_selection = {
        **selection,
        "document_title": "Scoped document",
    }

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Explain the proof",
                message_id=message_id,
                selection=selection,
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )
        await session.commit()

    assert prepared.thread_id == thread_id
    assert prepared.canonical_base == CanonicalRunBase.initial()
    assert prepared.turn_id is not None
    assert prepared.context["project_id"] == str(project_id)
    assert prepared.context["selection"] == enriched_selection
    assert prepared.context["currentPdfName"] == "paper.pdf"
    assert prepared.context["currentPdfDocumentId"] == str(document_id)
    assert prepared.replacement_plan is None
    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "You are an expert assistant" in prepared.agent_input["messages"][0].content
    assert "<active_selection>" in prepared.agent_input["messages"][0].content
    agent_message = prepared.agent_input["messages"][1]
    assert isinstance(agent_message, HumanMessage)
    assert agent_message.id == str(message_id)
    assert agent_message.content == "Explain the proof"

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        messages = await ChatRepository(session).list_messages(thread_id)
        submitted_anchor = await session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.message_id == message_id
            )
        )

    assert thread is not None
    assert thread.title == "New chat"
    assert thread.metadata_json is not None
    baseline = thread.metadata_json["context_baseline"]
    assert baseline["schemaVersion"] == 1
    assert baseline["initialCurrentPdfName"] == "paper.pdf"
    assert baseline["projectDocuments"]["items"][0]["is_current"] is True
    assert "projectDocumentIds" not in baseline
    assert baseline["projectDocumentSnapshots"][0]["id"] == str(document_id)
    assert baseline["projectDocumentSnapshots"][0]["title"] == "Scoped document"
    assert baseline["projectDocumentSnapshots"][0]["status"] == "uploaded"
    assert "has_ocr" not in baseline["projectDocumentSnapshots"][0]
    assert [(message.role, message.content) for message in messages] == [
        (
            ChatMessageRole.context,
            f"<active_selection>\nDocument id: {document_id}\nDocument title: Scoped document\nPages: 1\nText:\n  selected text\n</active_selection>",
        ),
        (ChatMessageRole.human, "Explain the proof"),
    ]
    assert [(message.id, message.role) for message in messages] == [
        (messages[0].id, ChatMessageRole.context),
        (message_id, ChatMessageRole.human),
    ]
    assert messages[0].metadata_json == {"selection": enriched_selection}
    assert messages[0].is_generated_context is True
    assert messages[0].context_event == "active_selection"
    assert UUID(str(messages[0].context_human_message_id)) == message_id
    assert messages[1].metadata_json == {"selection": selection}
    assert messages[1].turn_id == prepared.turn_id
    assert submitted_anchor is not None
    assert submitted_anchor.document_id == document_id
    assert submitted_anchor.thread_id == thread_id
    assert submitted_anchor.source == DocumentChatAnchorSource.submitted_selection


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
            payload=chat_run_request(message="Keep session usable"),
        )
        assert await session.scalar(text("select 1")) == 1


async def test_failed_admission_commit_rolls_back_human_context_and_thread_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    message_id = uuid4()
    async with session_factory() as session:
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        thread.metadata_json = {"retained": {"unchanged": True}}
        await session.commit()

    coordinator = ThreadRunCoordinator(session_factory)

    async def fail_before_commit(active, prepared, session) -> None:
        del active, prepared
        staged_thread = await ChatRepository(session).get_thread_basic(thread_id)
        staged_messages = await ChatRepository(session).list_messages(thread_id)
        assert staged_thread is not None
        assert staged_thread.metadata_json is not None
        assert staged_thread.metadata_json["retained"] == {"unchanged": True}
        assert "current_pdf_state" in staged_thread.metadata_json
        assert "context_baseline" in staged_thread.metadata_json
        assert any(message.role == ChatMessageRole.human for message in staged_messages)
        assert any(
            message.role == ChatMessageRole.context for message in staged_messages
        )
        raise RuntimeError("forced failure immediately before admission commit")

    monkeypatch.setattr(coordinator, "_commit_admission", fail_before_commit)

    async def prepare(session: AsyncSession):
        return await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Retry me after the failure",
                message_id=message_id,
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                selection={
                    "document_id": str(document_id),
                    "text": "selected text",
                    "pages": [
                        {
                            "page_index": 0,
                            "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                        }
                    ],
                },
            ),
        )

    async def execute(*args: object) -> None:
        del args
        raise AssertionError("A rejected admission must not execute the model.")

    async def ineligible() -> IneligibleRegeneration:
        return IneligibleRegeneration()

    try:
        with pytest.raises(
            RuntimeError,
            match="forced failure immediately before admission commit",
        ):
            await coordinator.admit(
                thread_id=thread_id,
                command=SubmitRunCommand(human_message_id=message_id),
                prepare=prepare,
                execute=execute,  # type: ignore[arg-type]
                eligibility_loader=ineligible,
            )

        await coordinator.ensure_threads_inactive((thread_id,))
    finally:
        await coordinator.shutdown()

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
        thread = await ChatRepository(session).get_thread(thread_id)
        anchor = await session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.message_id == message_id
            )
        )

    assert messages == []
    assert anchor is None
    assert thread is not None
    assert thread.metadata_json == {"retained": {"unchanged": True}}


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
        "document_title": "Scoped document",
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
    app_logger = logging.getLogger("app")
    app_logger.addHandler(caplog.handler)

    try:
        with caplog.at_level(logging.INFO, logger=chat_run_service_module.__name__):
            async with session_factory() as session:
                prepared = await ChatRunService(
                    session, checkpoint_history_dependency()
                ).prepare_new_run_for_streaming(
                    thread_id=thread_id,
                    payload=ChatRunRequest(
                        message="Explain the proof",
                        message_id=message_id,
                        selection=selection,
                    ),
                )
                await session.commit()
    finally:
        app_logger.removeHandler(caplog.handler)

    assert prepared.context["selection"] == expected_selection
    assert "debug_metrics" not in prepared.agent_input["messages"][0].content

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)

    assert messages[0].metadata_json is not None
    assert messages[0].metadata_json["selection"] == expected_selection
    assert messages[1].metadata_json == {"selection": expected_selection}

    records = [
        record
        for record in caplog.records
        if record.message == "selection_debug_metrics"
    ]
    assert len(records) == 1
    logged = records[0].selection_debug_metrics
    assert logged["thread_id"] == str(thread_id)
    assert logged["human_message_id"] == str(message_id)
    assert logged["document_id"] == str(document_id)
    assert logged["metrics"] == {
        "resolution_method": "alignment",
        "final_resolution_method": "alignment_statement_expanded",
        "text_match_score": 0.95,
        "raw_text_length": 13,
        "selected_page_indices": [0],
        "partial_line_expanded": True,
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
            payload=chat_run_request(
                message="Explain without full load",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )

    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    human_message = prepared.agent_input["messages"][1]
    assert isinstance(human_message, HumanMessage)
    assert human_message.id is not None
    assert human_message.content == "Explain without full load"


async def test_replace_context_messages_for_human_batches_context_creation(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id = uuid4()
    old_turn_id = uuid4()
    new_turn_id = uuid4()
    selection = {
        "document_id": str(uuid4()),
        "text": "new selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }
    page = {
        "document_id": selection["document_id"],
        "page_index": 1,
        "page_number": 2,
    }

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="human",
            message_id=human_id,
            turn_id=old_turn_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=old_turn_id,
            generated_context_drafts=(
                GeneratedContextMessageDraft(
                    event="active_selection",
                    content="old context",
                    metadata_json={
                        "selection": {
                            "document_id": selection["document_id"],
                            "pages": [{"page_index": 0, "rects": []}],
                            "text": "old selected text",
                        }
                    },
                ),
            ),
        )
        await session.commit()

    async def fail_create_message(*args: object, **kwargs: object) -> ChatMessage:
        del args, kwargs
        raise AssertionError("context replacement should not call create_message")

    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selection=selection,
            current_pdf=CurrentPdfContext(
                name="paper.pdf",
                document_id=selection["document_id"],
                page=page,
            ),
            include_reading_position=True,
        )
    )
    monkeypatch.setattr(ChatRepository, "create_message", fail_create_message)

    async with session_factory() as session:
        await ChatRepository(session).replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=new_turn_id,
            generated_context_drafts=drafts,
        )
        await session.commit()

    async with session_factory() as session:
        messages = list(
            (
                await session.scalars(
                    select(ChatMessage)
                    .where(ChatMessage.thread_id == thread_id)
                    .where(ChatMessage.is_generated_context.is_(True))
                    .where(ChatMessage.context_human_message_id == human_id)
                    .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
                )
            ).all()
        )
    assert [message.content for message in messages] == [
        drafts[0].content,
        drafts[1].content,
    ]
    assert [message.metadata_json for message in messages] == [
        drafts[0].metadata_json,
        drafts[1].metadata_json,
    ]
    assert {message.turn_id for message in messages} == {new_turn_id}
    assert all(message.is_generated_context for message in messages)
    assert [message.context_event for message in messages] == [
        "reading_position",
        "active_selection",
    ]
    assert {message.context_human_message_id for message in messages} == {human_id}


async def test_generated_context_rows_cascade_when_human_message_is_deleted(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id = uuid4()
    turn_id = uuid4()
    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selection={
                "document_id": str(uuid4()),
                "text": "selected text",
                "pages": [{"page_index": 0, "rects": []}],
            },
            current_pdf=CurrentPdfContext(),
        )
    )

    async with session_factory() as session:
        await session.execute(text("PRAGMA foreign_keys=ON"))
        repository = ChatRepository(session)
        human = await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="human",
            message_id=human_id,
            turn_id=turn_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=turn_id,
            generated_context_drafts=drafts,
        )
        await session.delete(human)
        await session.commit()

    async with session_factory() as session:
        await session.execute(text("PRAGMA foreign_keys=ON"))
        messages = await ChatRepository(session).list_messages(thread_id)
    assert messages == []
