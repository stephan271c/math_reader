from __future__ import annotations

from typing import Any
from uuid import UUID

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.checkpoints import CanonicalCheckpointRef
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository
from app.chat.runs.retained import RetainedChatRunExecution
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.streaming.protocol import (
    DataStatementMentionAnnotationsChunk,
    FinishChunk,
    MessageMetadataChunk,
    TextDeltaChunk,
    TextEndChunk,
)
from app.chat.streaming.response import stream_chat_run
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from tests.app.chat_agent_helpers import _prepared_pdf_chat_context
from tests.app.chat_streaming_helpers import _message_stream_part
from tests.app.factories import AppTestFactory


class _OneTextAgentStream:
    def __init__(self, text: str) -> None:
        self._text = text
        self._yielded = False

    def __aiter__(self) -> _OneTextAgentStream:
        return self

    async def __anext__(self) -> dict[str, object]:
        if self._yielded:
            raise StopAsyncIteration
        self._yielded = True
        return _message_stream_part(self._text)

    async def aclose(self) -> None:
        return None


class _OneTextAgent:
    def __init__(self, text: str) -> None:
        self.stream = _OneTextAgentStream(text)

    def astream(self, *_args: object, **_kwargs: object) -> _OneTextAgentStream:
        return self.stream


class _CheckpointHistory:
    async def canonical_ref_for_completed_assistant(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        assistant_run_id: UUID,
    ) -> CanonicalCheckpointRef:
        del thread_id
        return CanonicalCheckpointRef(
            checkpoint_id="statement-mention-completion",
            turn_id=turn_id,
            producer_assistant_run_id=assistant_run_id,
        )


class _TimingRecorder:
    async def record_event_record(self, _record: Any) -> None:
        return None


async def _prepared_run(
    *,
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
    with_current_pdf: bool,
) -> tuple[PreparedChatRun, UUID]:
    project_id, document_id = await app_factory.create_project_with_ocr_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    (human_message_id,) = await app_factory.seed_messages(
        thread_id,
        [(ChatMessageRole.human, "question")],
    )
    async with session_factory() as session:
        human = await ChatRepository(session).get_message(thread_id, human_message_id)
        assert human is not None and human.turn_id is not None
        turn_id = human.turn_id
        await StatementIndexRepository(session).replace_for_document(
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

    current_pdf = CurrentPdfContext(
        document_id=str(document_id) if with_current_pdf else None
    )
    return (
        PreparedChatRun(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            agent_input={"messages": []},
            context=_prepared_pdf_chat_context(
                project_id=project_id,
                current_pdf=current_pdf,
            ),
            canonical_base=CanonicalRunBase.initial(),
        ),
        document_id,
    )


def _stream(prepared: PreparedChatRun, execution: RetainedChatRunExecution):
    return stream_chat_run(
        agent=_OneTextAgent("😀 See Theorem 4.5"),
        observability_service=_TimingRecorder(),
        request_id="req-statement-mention-completion",
        prepared=prepared,
        checkpoint_history=_CheckpointHistory(),
        execution=execution,
    )


async def test_live_final_parts_equal_history_reload_parts(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    prepared, _ = await _prepared_run(
        app_factory=app_factory,
        session_factory=session_factory,
        with_current_pdf=True,
    )

    chunks = [chunk async for chunk in _stream(prepared, RetainedChatRunExecution())]
    text = "".join(chunk.delta for chunk in chunks if isinstance(chunk, TextDeltaChunk))
    annotation_chunks = [
        chunk
        for chunk in chunks
        if isinstance(chunk, DataStatementMentionAnnotationsChunk)
    ]
    assert len(annotation_chunks) == 1
    annotation = annotation_chunks[0]
    text_end_index = next(
        index for index, chunk in enumerate(chunks) if isinstance(chunk, TextEndChunk)
    )
    annotation_index = chunks.index(annotation)
    metadata_index = next(
        index
        for index, chunk in enumerate(chunks)
        if isinstance(chunk, MessageMetadataChunk)
    )
    finish_index = next(
        index for index, chunk in enumerate(chunks) if isinstance(chunk, FinishChunk)
    )
    assert text_end_index < annotation_index < metadata_index < finish_index
    occurrence = annotation.data.occurrences[0]
    assert (occurrence.start_utf16, occurrence.end_utf16) == (7, 18)
    text_utf16 = text.encode("utf-16-le")
    assert (
        text_utf16[occurrence.start_utf16 * 2 : occurrence.end_utf16 * 2].decode(
            "utf-16-le"
        )
        == "Theorem 4.5"
    )
    live_parts = [
        {"type": "text", "text": text, "state": "done"},
        annotation.model_dump(mode="json", by_alias=True),
    ]

    async with session_factory() as session:
        history = await ChatRepository(session).read_canonical_history(
            prepared.thread_id
        )
    assert history is not None
    stored_assistant = history.messages[-1]
    assert stored_assistant.metadata_json is not None
    assert stored_assistant.metadata_json["ui_parts"] == live_parts

    response = await client.get(f"/api/v1/chat/threads/{prepared.thread_id}/messages")

    assert response.status_code == 200
    assistant = response.json()[-1]
    assert assistant["metadata_json"]["ui_parts"] == live_parts


async def test_disconnect_after_annotation_commit_keeps_one_durable_owner(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared, _ = await _prepared_run(
        app_factory=app_factory,
        session_factory=session_factory,
        with_current_pdf=True,
    )
    execution = RetainedChatRunExecution()
    stream = _stream(prepared, execution)

    while True:
        chunk = await anext(stream)
        if isinstance(chunk, DataStatementMentionAnnotationsChunk):
            break
    assert execution.durable_commit_won

    await stream.aclose()

    async def unexpected_legacy_registry_load(*_args: object, **_kwargs: object):
        raise AssertionError("history must reuse the explicit durable annotation part")

    monkeypatch.setattr(
        StatementIndexRepository,
        "list_document_statement_records",
        unexpected_legacy_registry_load,
    )
    response = await client.get(f"/api/v1/chat/threads/{prepared.thread_id}/messages")
    assert response.status_code == 200
    assistant = response.json()[-1]
    annotation_parts = [
        part
        for part in assistant["metadata_json"]["ui_parts"]
        if part["type"] == "data-statement-mention-annotations"
    ]
    assert len(annotation_parts) == 1

    async with session_factory() as session:
        history = await ChatRepository(session).read_canonical_history(
            prepared.thread_id
        )
    assert history is not None
    assert [message.role for message in history.messages].count(ChatMessageRole.ai) == 1


async def test_no_current_pdf_leaves_annotation_part_absent(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    prepared, _ = await _prepared_run(
        app_factory=app_factory,
        session_factory=session_factory,
        with_current_pdf=False,
    )

    chunks = [chunk async for chunk in _stream(prepared, RetainedChatRunExecution())]
    assert not any(
        isinstance(chunk, DataStatementMentionAnnotationsChunk) for chunk in chunks
    )

    response = await client.get(f"/api/v1/chat/threads/{prepared.thread_id}/messages")
    assert response.status_code == 200
    parts = response.json()[-1]["metadata_json"]["ui_parts"]
    assert not any(
        part["type"] == "data-statement-mention-annotations" for part in parts
    )
