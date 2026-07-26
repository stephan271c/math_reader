from __future__ import annotations

from typing import cast
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.context.message_metadata_types import PersistedToolPart
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.enums import ChatMessageRole
from app.chat.public_metadata import project_public_chat_message_metadata
from app.chat.repository import ChatRepository
from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
    UnansweredRegenerationReplacementPlan,
)
from app.chat.streaming.mapper import AssistantStreamState, StreamEventMapper
from app.chat.streaming.persistence import (
    citation_context_from_chat_context,
    persist_assistant_message,
    stream_message_metadata,
)
from app.chat.streaming.protocol import ToolInputAvailableChunk
from app.chat.streaming.tool_parts import ToolOutputResult
from tests.app.chat_agent_helpers import _prepared_pdf_chat_context
from tests.app.factories import AppTestFactory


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
            assistant_message_id=replacement_id,
            turn_id=turn_id,
            emitted_text="replacement",
            persisted_ui_parts=[],
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=human_id,
                turn_id=turn_id,
                expected_assistant_message_id=previous_assistant_id,
            ),
            canonical_checkpoint=checkpoint,
        )
    assert str(exc_info.value) == expected_error

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.content) for message in messages] == [
        (human_id, "question"),
        (previous_assistant_id, "canonical answer"),
    ]


def test_citation_context_from_chat_context_uses_current_pdf_document_id() -> None:
    assert citation_context_from_chat_context(
        _prepared_pdf_chat_context(
            project_id=uuid4(),
            current_pdf=CurrentPdfContext(document_id="  doc-active  "),
        )
    ) == {"current_pdf_document_id": "doc-active"}
    assert (
        citation_context_from_chat_context(
            _prepared_pdf_chat_context(
                project_id=uuid4(),
                current_pdf=CurrentPdfContext(document_id="   "),
            )
        )
        is None
    )
    assert (
        citation_context_from_chat_context(
            _prepared_pdf_chat_context(project_id=uuid4())
        )
        is None
    )


def test_stream_message_metadata_includes_backend_id_and_optional_citation() -> None:
    assistant_message_id = uuid4()

    assert stream_message_metadata(
        assistant_message_id=assistant_message_id,
        citation_context=None,
    ) == {"backend_message_id": str(assistant_message_id)}
    assert stream_message_metadata(
        assistant_message_id=assistant_message_id,
        citation_context={"current_pdf_document_id": "doc-active"},
    ) == {
        "backend_message_id": str(assistant_message_id),
        "citation_context": {"current_pdf_document_id": "doc-active"},
    }


async def test_repository_json_is_detached_from_completed_stream_state(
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
                                    "id": "call-1",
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
    tool_input_event = events[1]
    assert isinstance(tool_input_event, ToolInputAvailableChunk)
    assert tool_input_event.input == {}
    statement_input_event = events[3]
    assert isinstance(statement_input_event, ToolInputAvailableChunk)
    assert statement_input_event.input == {
        "query": "Theorem 1.1",
        "document_id": "doc-1",
    }
    state.complete_tool_call(
        tool_call_id="call-1",
        output_result=ToolOutputResult(
            status="success",
            output=[{"id": "doc-1", "title": "Notes", "status": "fully_indexed"}],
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

    completed_tool = cast(PersistedToolPart, completed.persisted_ui_parts[1])
    completed_statement = cast(PersistedToolPart, completed.persisted_ui_parts[3])
    assert completed_statement["input"] == statement_input_event.input
    completed_tool["output"][0]["title"] = "Completed-state mutation"

    async with session_factory() as session:
        stored = await ChatRepository(session).get_message(
            thread_id,
            completed.assistant_message_id,
        )
        assert stored is not None
        assert stored.metadata_json is not None
        stored_tool = cast(PersistedToolPart, stored.metadata_json["ui_parts"][1])
        stored_statement = cast(
            PersistedToolPart,
            stored.metadata_json["ui_parts"][3],
        )
        assert stored_tool["input"] == tool_input_event.input
        assert stored_tool["output"][0]["title"] == "Notes"
        assert stored_statement["input"] == statement_input_event.input
        projected = project_public_chat_message_metadata(
            role=stored.role,
            metadata=stored.metadata_json,
        )
        assert projected is not None
        projected_tool = projected.model_dump(mode="json")["ui_parts"][1]
        projected_statement = projected.model_dump(mode="json")["ui_parts"][3]
        assert projected_tool["input"] == tool_input_event.input
        assert projected_tool["output"][0]["title"] == "Notes"
        assert projected_statement["input"] == statement_input_event.input
        stored_tool["output"][0]["title"] = "ORM mutation"

    assert completed_tool["output"][0]["title"] == "Completed-state mutation"


async def test_assistant_persistence_touches_thread_once_without_refreshing_message(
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
        assert human is not None
        assert human.turn_id is not None
        turn_id = human.turn_id

    statements: list[str] = []
    flushes: list[None] = []
    engine = session_factory.kw["bind"]
    sync_session_class = session_factory.class_.sync_session_class

    def capture_sql(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: object,
    ) -> None:
        statements.append(" ".join(statement.split()))

    def count_flush(*_args: object) -> None:
        flushes.append(None)

    assistant_id = uuid4()
    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    event.listen(sync_session_class, "after_flush", count_flush)
    try:
        await persist_assistant_message(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            turn_id=turn_id,
            emitted_text="answer",
            persisted_ui_parts=[],
            canonical_checkpoint=CanonicalCheckpointRef(
                checkpoint_id="checkpoint-query-count",
                turn_id=turn_id,
                producer_assistant_run_id=assistant_id,
            ),
        )
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)
        event.remove(
            sync_session_class,
            "after_flush",
            count_flush,
        )

    assert len(flushes) == 1
    assert sum("UPDATE chat_threads" in statement for statement in statements) == 1
    assert not any(
        statement.startswith("SELECT") and "FROM chat_messages" in statement
        for statement in statements
    )


@pytest.mark.parametrize("answered", [True, False], ids=["answered", "unanswered"])
async def test_regeneration_settlement_flushes_once_without_eligibility_rereads(
    answered: bool,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    seeded_ids = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            *([(ChatMessageRole.ai, "old answer")] if answered else []),
        ],
    )
    human_id = seeded_ids[0]
    old_assistant_id = seeded_ids[1] if answered else None
    async with session_factory() as session:
        human = await ChatRepository(session).get_message(thread_id, human_id)
        assert human is not None
        assert human.turn_id is not None
        turn_id = human.turn_id

    statements: list[str] = []
    flushes: list[None] = []
    engine = session_factory.kw["bind"]
    sync_session_class = session_factory.class_.sync_session_class

    def capture_sql(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: object,
    ) -> None:
        statements.append(" ".join(statement.split()))

    def count_flush(*_args: object) -> None:
        flushes.append(None)

    replacement_id = uuid4()
    replacement_plan = (
        AnsweredRegenerationReplacementPlan(
            human_message_id=human_id,
            turn_id=turn_id,
            expected_assistant_message_id=old_assistant_id,
        )
        if old_assistant_id is not None
        else UnansweredRegenerationReplacementPlan(
            human_message_id=human_id,
            turn_id=turn_id,
        )
    )
    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    event.listen(sync_session_class, "after_flush", count_flush)
    try:
        await persist_assistant_message(
            thread_id=thread_id,
            assistant_message_id=replacement_id,
            turn_id=turn_id,
            emitted_text="replacement",
            persisted_ui_parts=[],
            replacement_plan=replacement_plan,
            canonical_checkpoint=CanonicalCheckpointRef(
                checkpoint_id="replacement-checkpoint",
                turn_id=turn_id,
                producer_assistant_run_id=replacement_id,
            ),
        )
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)
        event.remove(sync_session_class, "after_flush", count_flush)

    transcript_selects = [
        statement
        for statement in statements
        if statement.startswith("SELECT") and "FROM chat_messages" in statement
    ]
    assert len(flushes) == 1
    assert len(transcript_selects) == (1 if answered else 0)

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.content) for message in messages] == [
        (human_id, "question"),
        (replacement_id, "replacement"),
    ]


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

    async def fail_create_message(self, **kwargs):
        del self, kwargs
        raise RuntimeError("assistant insert failed")

    monkeypatch.setattr(ChatRepository, "create_message", fail_create_message)
    replacement_id = uuid4()
    with pytest.raises(RuntimeError, match="assistant insert failed"):
        await persist_assistant_message(
            thread_id=thread_id,
            assistant_message_id=replacement_id,
            turn_id=turn_id,
            emitted_text="replacement",
            persisted_ui_parts=[],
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
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.content) for message in messages] == [
        (human_id, "question"),
        (previous_assistant_id, "canonical answer"),
    ]
