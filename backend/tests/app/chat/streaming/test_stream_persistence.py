from __future__ import annotations

from typing import Any, cast
from datetime import datetime, timezone
from uuid import uuid4

import pytest
from app.chat.assistant_payloads import (
    AssistantProjectDocumentsResult,
    AssistantProjectDocumentSummary,
    AssistantToolInputSummary,
)
from app.chat.checkpoints import CanonicalCheckpointRef
from app.chat.context.assistant_metadata import (
    AssistantCitationContext,
    AssistantReasoningPart,
    AssistantTextPart,
    AssistantToolOutputPart,
)
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.snapshot import ChatContextBreakdown, ChatContextSnapshot
from app.chat.enums import ChatMessageRole
from app.chat.public_metadata import project_public_chat_message_metadata
from app.chat.repository import ChatRepository
from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
)
from app.chat.streaming.mapper import AssistantStreamState, StreamEventMapper
from app.chat.streaming.persistence import (
    citation_context_from_chat_context,
    persist_assistant_message,
    stream_message_metadata,
)
from app.chat.streaming.protocol import ToolInputAvailableChunk
from app.chat.streaming.tool_parts import ToolOutputResult
from app.statement_index.sanitization import AppResolvedStatements
from langchain_core.messages import AIMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from tests.app.chat_agent_helpers import _prepared_pdf_chat_context
from tests.app.chat_message_test_support import list_persisted_chat_messages
from tests.app.factories import AppTestFactory
from tests.app.statement_index.raw_row_seeding import seed_statement_index_rows


async def test_persist_assistant_message_revalidates_checkpoint_reference() -> None:
    turn_id = uuid4()
    assistant_id = uuid4()
    invalid_ref = object.__new__(CanonicalCheckpointRef)
    object.__setattr__(invalid_ref, "checkpoint_id", "   ")
    object.__setattr__(invalid_ref, "turn_id", turn_id)
    object.__setattr__(invalid_ref, "producer_assistant_run_id", assistant_id)

    with pytest.raises(ValueError, match="nonblank string"):
        await persist_assistant_message(
            thread_id=uuid4(),
            human_message_id=uuid4(),
            assistant_message_id=assistant_id,
            turn_id=turn_id,
            emitted_text="not persisted",
            persisted_ui_parts=[],
            canonical_checkpoint=invalid_ref,
        )


@pytest.mark.parametrize(
    ("mismatched_identity", "expected_error"),
    [
        (
            "turn",
            "Canonical checkpoint turn does not match the assistant turn.",
        ),
        (
            "producer",
            "Canonical checkpoint producer does not match the assistant run.",
        ),
    ],
)
async def test_persist_assistant_message_rejects_cross_identity_checkpoint_before_mutation(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    mismatched_identity: str,
    expected_error: str,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, previous_assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "canonical answer"),
        ],
    )
    async with session_factory() as session:
        previous = await ChatRepository(session).get_message(
            thread_id, previous_assistant_id
        )
        assert previous is not None
        turn_id = previous.turn_id
        assert turn_id is not None
        previous.metadata_json = {
            "ui_parts": [
                {"type": "reasoning", "text": "previous trace", "state": "done"},
                {"type": "text", "text": "canonical answer", "state": "done"},
            ],
        }
        await session.commit()

    replacement_id = uuid4()
    checkpoint = CanonicalCheckpointRef(
        checkpoint_id="replacement-checkpoint",
        turn_id=(uuid4() if mismatched_identity == "turn" else turn_id),
        producer_assistant_run_id=(
            uuid4() if mismatched_identity == "producer" else replacement_id
        ),
    )
    with pytest.raises(ValueError) as exc_info:
        await persist_assistant_message(
            thread_id=thread_id,
            human_message_id=human_id,
            assistant_message_id=replacement_id,
            turn_id=turn_id,
            emitted_text="replacement",
            persisted_ui_parts=[
                AssistantReasoningPart(
                    type="reasoning", text="replacement trace", state="done"
                ),
                AssistantTextPart(type="text", text="replacement", state="done"),
            ],
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=human_id,
                turn_id=turn_id,
                expected_assistant_message_id=previous_assistant_id,
            ),
            canonical_checkpoint=checkpoint,
        )
    assert str(exc_info.value) == expected_error

    async with session_factory() as session:
        messages = await list_persisted_chat_messages(session, thread_id)
    assert [(message.id, message.content) for message in messages] == [
        (human_id, "question"),
        (previous_assistant_id, "canonical answer"),
    ]


async def test_assistant_replacement_advances_canonical_revision_once(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, previous_assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )
    async with session_factory() as session:
        repository = ChatRepository(session)
        previous = await repository.get_message(thread_id, previous_assistant_id)
        assert previous is not None and previous.turn_id is not None
        turn_id = previous.turn_id
        await repository.set_human_input_checkpoint(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=turn_id,
            checkpoint_id="old-input-checkpoint",
        )
        await session.commit()

    replacement_id = uuid4()
    await persist_assistant_message(
        thread_id=thread_id,
        human_message_id=human_id,
        assistant_message_id=replacement_id,
        turn_id=turn_id,
        emitted_text="new answer",
        persisted_ui_parts=[
            AssistantTextPart(type="text", text="new answer", state="done")
        ],
        replacement_plan=AnsweredRegenerationReplacementPlan(
            human_message_id=human_id,
            turn_id=turn_id,
            expected_assistant_message_id=previous_assistant_id,
        ),
        canonical_checkpoint=CanonicalCheckpointRef(
            checkpoint_id="replacement-checkpoint",
            turn_id=turn_id,
            producer_assistant_run_id=replacement_id,
        ),
        input_checkpoint_id="replacement-input-checkpoint",
    )

    async with session_factory() as session:
        history = await ChatRepository(session).read_canonical_history(thread_id)
    assert history is not None
    assert history.canonical_revision == 1
    assert [(message.id, message.content) for message in history.messages] == [
        (human_id, "question"),
        (replacement_id, ""),
    ]
    replacement = history.messages[-1]
    assert history.messages[0].input_checkpoint_id == "replacement-input-checkpoint"
    assert replacement.metadata_json is not None
    assert replacement.metadata_json["ui_parts"] == [
        {"type": "text", "text": "new answer", "state": "done"}
    ]


async def test_context_snapshot_uses_and_persists_the_committed_revision(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    (human_id,) = await app_factory.seed_messages(
        thread_id,
        [(ChatMessageRole.human, "question")],
    )
    async with session_factory() as session:
        human = await ChatRepository(session).get_message(thread_id, human_id)
        assert human is not None and human.turn_id is not None
        turn_id = human.turn_id

    assistant_id = uuid4()
    built: list[ChatContextSnapshot] = []

    def snapshot_for_revision(revision: int) -> ChatContextSnapshot:
        snapshot = ChatContextSnapshot(
            thread_id=thread_id,
            canonical_revision=revision,
            provider_slug="openai",
            remote_model_id="model",
            context_limit_tokens=100_000,
            used_tokens=25,
            remaining_tokens=99_975,
            effective_compaction_threshold_tokens=90_000,
            compaction_threshold_source="default",
            breakdown=ChatContextBreakdown(
                input_tokens=20,
                reasoning_tokens=0,
                tool_call_tokens=0,
                output_tokens=5,
            ),
            accounting_provenance="authoritative",
            updated_at=datetime.now(timezone.utc),
        )
        built.append(snapshot)
        return snapshot

    await persist_assistant_message(
        thread_id=thread_id,
        human_message_id=human_id,
        assistant_message_id=assistant_id,
        turn_id=turn_id,
        emitted_text="answer",
        persisted_ui_parts=[
            AssistantTextPart(type="text", text="answer", state="done")
        ],
        canonical_checkpoint=CanonicalCheckpointRef(
            checkpoint_id="context-checkpoint",
            turn_id=turn_id,
            producer_assistant_run_id=assistant_id,
        ),
        context_snapshot_builder=snapshot_for_revision,
    )

    async with session_factory() as session:
        history = await ChatRepository(session).read_canonical_history(thread_id)
    assert history is not None
    assert len(built) == 1
    assert built[0].canonical_revision == history.canonical_revision
    stored = history.messages[-1]
    public = project_public_chat_message_metadata(
        message_id=stored.id,
        role=stored.role,
        metadata=stored.metadata_json,
    )
    assert public is not None
    assert public.context_snapshot == built[0]


def test_citation_context_preserves_admitted_current_pdf_document_id() -> None:
    document_id = str(uuid4())
    citation = citation_context_from_chat_context(
        _prepared_pdf_chat_context(
            project_id=uuid4(),
            current_pdf=CurrentPdfContext(document_id=document_id),
        )
    )
    assert citation is not None
    assert citation.model_dump() == {"current_pdf_document_id": document_id}
    assert (
        citation_context_from_chat_context(
            _prepared_pdf_chat_context(project_id=uuid4())
        )
        is None
    )


def test_stream_message_metadata_only_includes_optional_citation_context() -> None:
    assert stream_message_metadata(citation_context=None) is None
    assert stream_message_metadata(
        citation_context=AssistantCitationContext(current_pdf_document_id="doc-active"),
    ) == {
        "citation_context": {"current_pdf_document_id": "doc-active"},
    }


async def test_persistence_appends_part_relative_annotations_before_commit(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    (human_id,) = await app_factory.seed_messages(
        thread_id,
        [(ChatMessageRole.human, "question")],
    )
    async with session_factory() as session:
        human = await ChatRepository(session).get_message(thread_id, human_id)
        assert human is not None and human.turn_id is not None
        turn_id = human.turn_id
        await seed_statement_index_rows(
            session,
            document_id=document_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 4,
                            "type": "Theorem",
                            "author_label": "4.5",
                            "system_number": "5",
                            "statement": "Theorem 4.5.",
                        }
                    ]
                }
            ),
            ocr_markdown="Theorem 4.5.\n",
        )
        await session.commit()

    assistant_id = uuid4()
    annotation_part = await persist_assistant_message(
        thread_id=thread_id,
        human_message_id=human_id,
        assistant_message_id=assistant_id,
        turn_id=turn_id,
        emitted_text="😀 See Theorem 4.5",
        persisted_ui_parts=[
            AssistantReasoningPart(type="reasoning", text="trace", state="done"),
            AssistantToolOutputPart(
                type="tool-list_project_documents",
                toolCallId="call-list",
                title="Listing documents",
                state="output-available",
                input=AssistantToolInputSummary(summary="All project documents"),
            ),
            AssistantTextPart(
                type="text",
                text="😀 See Theorem 4.5",
                state="done",
            ),
        ],
        citation_context=AssistantCitationContext(
            current_pdf_document_id=str(document_id)
        ),
        canonical_checkpoint=CanonicalCheckpointRef(
            checkpoint_id="annotated-checkpoint",
            turn_id=turn_id,
            producer_assistant_run_id=assistant_id,
        ),
    )

    assert annotation_part is not None
    assert annotation_part.model_dump(mode="json") == {
        "type": "data-statement-mention-annotations",
        "data": {
            "occurrences": [
                {
                    "text_part_index": 2,
                    "start_utf16": 7,
                    "end_utf16": 18,
                    "overlap_group": None,
                    "statement_index": 4,
                    "statement_name": "Theorem 4.5",
                }
            ]
        },
    }

    async with session_factory() as session:
        stored = await ChatRepository(session).get_message(thread_id, assistant_id)
    assert stored is not None and stored.metadata_json is not None
    assert stored.metadata_json["ui_parts"][-1] == annotation_part.model_dump(
        mode="json"
    )
    occurrence = stored.metadata_json["ui_parts"][-1]["data"]["occurrences"][0]
    assert stored.metadata_json["ui_parts"][occurrence["text_part_index"]]["type"] == (
        "text"
    )


async def test_persistence_records_confirmed_empty_annotations_without_statement_rows(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    (human_id,) = await app_factory.seed_messages(
        thread_id,
        [(ChatMessageRole.human, "question")],
    )
    async with session_factory() as session:
        human = await ChatRepository(session).get_message(thread_id, human_id)
        assert human is not None and human.turn_id is not None
        turn_id = human.turn_id

    assistant_id = uuid4()
    annotation_part = await persist_assistant_message(
        thread_id=thread_id,
        human_message_id=human_id,
        assistant_message_id=assistant_id,
        turn_id=turn_id,
        emitted_text="Theorem 4.5 is unavailable.",
        persisted_ui_parts=[
            AssistantTextPart(
                type="text",
                text="Theorem 4.5 is unavailable.",
                state="done",
            )
        ],
        citation_context=AssistantCitationContext(
            current_pdf_document_id=str(document_id)
        ),
        canonical_checkpoint=CanonicalCheckpointRef(
            checkpoint_id="empty-annotations-checkpoint",
            turn_id=turn_id,
            producer_assistant_run_id=assistant_id,
        ),
    )

    assert annotation_part is not None
    assert annotation_part.data.occurrences == ()

    async with session_factory() as session:
        stored = await ChatRepository(session).get_message(thread_id, assistant_id)
    assert stored is not None and stored.metadata_json is not None
    assert stored.metadata_json["ui_parts"][-1] == {
        "type": "data-statement-mention-annotations",
        "data": {"occurrences": []},
    }


async def test_repository_json_is_detached_from_completed_stream_state(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    opaque_provider_id = "  tool-part-namespace-" + ("x" * 600) + "  "
    _, thread_id = await app_factory.create_thread()
    (human_id,) = await app_factory.seed_messages(
        thread_id,
        [(ChatMessageRole.human, "question")],
    )
    async with session_factory() as session:
        human = await ChatRepository(session).get_message(thread_id, human_id)
        assert human is not None
        assert human.turn_id is not None
        turn_id = human.turn_id

    state = AssistantStreamState()
    events = StreamEventMapper(state).events_from_agent_chunk(
        {
            "type": "updates",
            "data": {
                "agent": {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": opaque_provider_id,
                                    "name": "list_project_documents",
                                    "args": {},
                                    "type": "tool_call",
                                },
                                {
                                    "id": "call-2",
                                    "name": "statement_search",
                                    "args": {
                                        "query": "Theorem 1.1",
                                        "document_id": "doc-1",
                                    },
                                    "type": "tool_call",
                                },
                            ],
                        )
                    ]
                }
            },
        }
    )
    tool_input_event = events[0]
    assert isinstance(tool_input_event, ToolInputAvailableChunk)
    assert tool_input_event.input == AssistantToolInputSummary(
        summary="All project documents"
    )
    statement_input_event = events[1]
    assert isinstance(statement_input_event, ToolInputAvailableChunk)
    assert statement_input_event.input == AssistantToolInputSummary(
        summary="Query: Theorem 1.1"
    )
    state.complete_tool_call(
        tool_call_id=opaque_provider_id,
        output_result=ToolOutputResult(
            status="success",
            output=AssistantProjectDocumentsResult(
                documents=(
                    AssistantProjectDocumentSummary(
                        id="doc-1",
                        title="Notes",
                        status="fully_indexed",
                    ),
                ),
                truncated=False,
            ),
            tool_name="list_project_documents",
        ),
        data_chunks=(),
    )
    state.complete_tool_call(
        tool_call_id="call-2",
        output_result=ToolOutputResult(
            status="success",
            output=None,
            tool_name="statement_search",
        ),
        data_chunks=(),
    )
    completed = state.completed()

    await persist_assistant_message(
        thread_id=thread_id,
        human_message_id=human_id,
        assistant_message_id=completed.assistant_message_id,
        turn_id=turn_id,
        emitted_text=completed.emitted_text,
        persisted_ui_parts=completed.persisted_ui_parts,
        canonical_checkpoint=CanonicalCheckpointRef(
            checkpoint_id="checkpoint-1",
            turn_id=turn_id,
            producer_assistant_run_id=completed.assistant_message_id,
        ),
    )

    completed_tool = cast(
        AssistantToolOutputPart,
        completed.persisted_ui_parts[0],
    )
    completed_statement = cast(
        AssistantToolOutputPart,
        completed.persisted_ui_parts[1],
    )
    assert completed_statement.input == AssistantToolInputSummary(
        summary="Query: Theorem 1.1"
    )

    async with session_factory() as session:
        stored = await ChatRepository(session).get_message(
            thread_id,
            completed.assistant_message_id,
        )
        assert stored is not None
        assert stored.metadata_json is not None
        stored_tool = cast(dict[str, Any], stored.metadata_json["ui_parts"][0])
        stored_statement = cast(
            dict[str, Any],
            stored.metadata_json["ui_parts"][1],
        )
        assert stored_tool["input"] == {"summary": "All project documents"}
        assert stored_tool["toolCallId"] == opaque_provider_id
        assert stored_tool["id"].startswith(f"part-{completed.assistant_message_id}-")
        assert len(stored_tool["id"]) <= 255
        assert "output" not in stored_tool
        assert stored_statement["input"] == {"summary": "Query: Theorem 1.1"}
        projected = project_public_chat_message_metadata(
            message_id=stored.id,
            role=stored.role,
            metadata=stored.metadata_json,
        )
        assert projected is not None
        projected_tool = projected.model_dump(mode="json")["ui_parts"][0]
        projected_statement = projected.model_dump(mode="json")["ui_parts"][1]
        assert projected_tool["input"] == {"summary": "All project documents"}
        assert "output" not in projected_tool
        assert projected_statement["input"] == {"summary": "Query: Theorem 1.1"}
        stored_tool["title"] = "ORM mutation"

    assert completed_tool.title != "ORM mutation"


async def test_assistant_database_failure_preserves_previous_canonical_assistant(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, previous_assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "canonical answer"),
        ],
    )
    async with session_factory() as session:
        previous = await ChatRepository(session).get_message(
            thread_id, previous_assistant_id
        )
        assert previous is not None
        turn_id = previous.turn_id
        assert turn_id is not None
        previous.metadata_json = {
            "ui_parts": [
                {"type": "reasoning", "text": "previous trace", "state": "done"},
                {"type": "text", "text": "canonical answer", "state": "done"},
            ],
        }
        await session.commit()

    async def fail_create_assistant_message(self, **kwargs):
        del self, kwargs
        raise RuntimeError("assistant insert failed")

    monkeypatch.setattr(
        ChatRepository,
        "create_assistant_message",
        fail_create_assistant_message,
    )
    replacement_id = uuid4()
    with pytest.raises(RuntimeError, match="assistant insert failed"):
        await persist_assistant_message(
            thread_id=thread_id,
            human_message_id=human_id,
            assistant_message_id=replacement_id,
            turn_id=turn_id,
            emitted_text="replacement",
            persisted_ui_parts=[
                AssistantReasoningPart(
                    type="reasoning", text="replacement trace", state="done"
                ),
                AssistantTextPart(type="text", text="replacement", state="done"),
            ],
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=human_id,
                turn_id=turn_id,
                expected_assistant_message_id=previous_assistant_id,
            ),
            canonical_checkpoint=CanonicalCheckpointRef(
                checkpoint_id="provisional-checkpoint",
                turn_id=turn_id,
                producer_assistant_run_id=replacement_id,
            ),
        )

    async with session_factory() as session:
        repository = ChatRepository(session)
        messages = await list_persisted_chat_messages(session, thread_id)
        revision = await repository.get_canonical_revision(thread_id)
    assert [(message.id, message.content) for message in messages] == [
        (human_id, "question"),
        (previous_assistant_id, "canonical answer"),
    ]
    assert messages[-1].metadata_json == {
        "ui_parts": [
            {"type": "reasoning", "text": "previous trace", "state": "done"},
            {"type": "text", "text": "canonical answer", "state": "done"},
        ],
    }
    assert revision == 0
