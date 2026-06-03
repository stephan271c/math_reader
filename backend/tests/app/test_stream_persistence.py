from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import ToolMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository
from app.chat.runs.service import ChatRunService
from app.chat.schemas import ChatEditRequest, ChatRerunRequest
from app.chat.streaming.persistence import (
    _ToolOutputResult,
    _assistant_metadata,
    _persisted_data_part,
    _rag_sources_chunk,
    _statement_search_source_chunk,
    _tool_output_result,
    PersistedUiParts,
    citation_context_from_chat_context,
    persist_assistant_message,
    stream_message_metadata,
)

from chat_streaming_helpers import (
    _CountingStreamingChatModel,
    _create_chat_thread,
    _install_test_pdf_chat_agent,
    _service_request,
)


async def _fail_list_messages(self: ChatRepository, thread_id: UUID) -> list[Any]:
    del self, thread_id
    raise AssertionError("list_messages should not be used")


def test_persisted_ui_parts_adds_tool_input_part() -> None:
    persisted = PersistedUiParts()

    persisted.add_tool_input(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input={"limit": 5},
        title="Listing documents",
    )

    assert persisted.parts == [
        {"type": "step-start"},
        {
            "type": "tool-list_project_documents",
            "toolCallId": "call-list",
            "state": "input-available",
            "input": {"limit": 5},
            "title": "Listing documents",
        },
    ]
    assert persisted.tool_part_indexes == {"call-list": 1}


def test_persisted_ui_parts_applies_successful_tool_output() -> None:
    persisted = PersistedUiParts()
    persisted.add_tool_input(
        tool_call_id="call-list",
        tool_name="list_project_documents",
        tool_input={},
        title="Listing documents",
    )

    persisted.apply_tool_output(
        "call-list",
        _ToolOutputResult(status="success", output=[]),
    )

    assert persisted.parts[1] == {
        "type": "tool-list_project_documents",
        "toolCallId": "call-list",
        "state": "output-available",
        "input": {},
        "title": "Listing documents",
        "output": [],
    }


def test_persisted_ui_parts_applies_error_tool_output() -> None:
    persisted = PersistedUiParts(
        parts=[
            {"type": "step-start"},
            {
                "type": "tool-read_file",
                "toolCallId": "call-read",
                "state": "output-available",
                "input": {"document_id": "doc-1"},
                "title": "Reading PDF markdown",
                "output": "old output",
            },
        ],
        tool_part_indexes={"call-read": 1},
    )

    persisted.apply_tool_output(
        "call-read",
        _ToolOutputResult(
            status="error",
            output="Document OCR unavailable",
            error_text="Document OCR unavailable",
        ),
    )

    assert persisted.parts[1] == {
        "type": "tool-read_file",
        "toolCallId": "call-read",
        "state": "output-error",
        "input": {"document_id": "doc-1"},
        "title": "Reading PDF markdown",
        "errorText": "Document OCR unavailable",
    }


def test_persisted_ui_parts_stale_tool_index_does_not_mutate_wrong_part() -> None:
    persisted = PersistedUiParts(
        parts=[{"type": "step-start"}],
        tool_part_indexes={"call-list": 99},
    )

    persisted.apply_tool_output(
        "call-list",
        _ToolOutputResult(status="success", output=[]),
    )
    persisted.apply_tool_output(
        "missing-call",
        _ToolOutputResult(status="error", output="bad", error_text="bad"),
    )

    assert persisted.parts == [{"type": "step-start"}]


def test_statement_search_data_part_persistence() -> None:
    artifact = {
        "toolCallId": None,
        "document_id": "doc-1",
        "document_title": "Doc One",
        "statement_index": 4,
        "name": "Lemma 4.4",
        "targets": [{"kind": "statement", "page_indices": [2]}],
    }
    output_result = _tool_output_result(
        ToolMessage(
            content='{"name":"Lemma 4.4","references":[],"used_by":[]}',
            name="statement_search",
            tool_call_id="call-statement",
            artifact=artifact,
        )
    )

    source_chunk = _statement_search_source_chunk("call-statement", output_result)

    assert source_chunk is not None
    assert source_chunk.id == "call-statement"
    assert _persisted_data_part(source_chunk) == {
        "type": "data-statement-search-source",
        "id": "call-statement",
        "data": {
            **artifact,
            "toolCallId": "call-statement",
        },
    }


def test_rag_sources_data_part_persistence() -> None:
    artifact = {
        "toolCallId": None,
        "sources": [
            {
                "sourceId": "doc-1:chunk:chunk_001",
                "documentId": "doc-1",
                "documentTitle": "Doc One",
                "chunkId": "chunk_001",
                "citationId": "doc-1:chunk:chunk_001",
                "title": "Doc One",
                "pageIndices": [2],
                "markdownStartLine": 20,
                "markdownEndLine": 30,
                "line_regions": [{"page_index": 2, "bbox_2d": [1, 2, 3, 4]}],
                "pdf_regions": [],
                "snippet": "Chunk preview",
            }
        ],
    }
    output_result = _tool_output_result(
        ToolMessage(
            content='[{"chunk_id":"chunk_001","statements":[]}]',
            name="retrieve_project_context",
            tool_call_id="call-rag",
            artifact=artifact,
        )
    )

    source_chunk = _rag_sources_chunk("call-rag", output_result)

    assert source_chunk is not None
    assert source_chunk.id == "call-rag"
    assert _persisted_data_part(source_chunk) == {
        "type": "data-rag-sources",
        "id": "call-rag",
        "data": {
            **artifact,
            "toolCallId": "call-rag",
        },
    }


def test_assistant_metadata_includes_ui_parts_citations_and_empty_marker() -> None:
    ui_parts = [{"type": "step-start"}]

    assert _assistant_metadata(
        emitted_text="Answer",
        persisted_ui_parts=ui_parts,
        citation_context={"current_pdf_document_id": "doc-active"},
    ) == {
        "ui_parts": ui_parts,
        "citation_context": {"current_pdf_document_id": "doc-active"},
    }
    assert _assistant_metadata(emitted_text="", persisted_ui_parts=[]) == {
        "empty_response": True
    }
    assert _assistant_metadata(emitted_text="Answer", persisted_ui_parts=[]) is None


def test_citation_context_from_chat_context_uses_current_pdf_document_id() -> None:
    assert citation_context_from_chat_context(
        {"currentPdfDocumentId": "  doc-active  "}
    ) == {"current_pdf_document_id": "doc-active"}
    assert citation_context_from_chat_context({"currentPdfDocumentId": "   "}) is None
    assert citation_context_from_chat_context({"currentPdfDocumentId": None}) is None
    assert citation_context_from_chat_context({}) is None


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


async def test_rerun_replacement_fails_if_thread_tail_changes(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Stale rerun"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original stale rerun"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request(app)
        ).prepare_rerun_for_streaming(
            thread_id=UUID(thread["id"]),
            assistant_message_id=UUID(messages[-1]["id"]),
            payload=ChatRerunRequest(),
        )
    async with session_factory() as session:
        await ChatRepository(session).create_message(
            thread_id=UUID(thread["id"]),
            role=ChatMessageRole.human,
            content="Concurrent human",
        )
        await session.commit()

    monkeypatch.setattr(ChatRepository, "list_messages", _fail_list_messages)
    with pytest.raises(RuntimeError, match="thread messages changed"):
        await persist_assistant_message(
            thread_id=UUID(thread["id"]),
            assistant_message_id=uuid4(),
            turn_id=prepared.turn_id,
            emitted_text="Replacement",
            persisted_ui_parts=[],
            replacement_plan=prepared.replacement_plan,
        )
    monkeypatch.undo()

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Original stale rerun",
        "Answer 1: Original stale rerun",
        "Concurrent human",
    ]


async def test_edit_replacement_fails_if_thread_tail_changes(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Stale edit"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original stale edit"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, _service_request(app)
        ).prepare_edit_for_streaming(
            thread_id=UUID(thread["id"]),
            human_message_id=UUID(messages[0]["id"]),
            payload=ChatEditRequest(message="Edited stale"),
        )
    async with session_factory() as session:
        await ChatRepository(session).create_message(
            thread_id=UUID(thread["id"]),
            role=ChatMessageRole.ai,
            content="Concurrent answer",
        )
        await session.commit()

    monkeypatch.setattr(ChatRepository, "list_messages", _fail_list_messages)
    with pytest.raises(RuntimeError, match="thread messages changed"):
        await persist_assistant_message(
            thread_id=UUID(thread["id"]),
            assistant_message_id=uuid4(),
            turn_id=prepared.turn_id,
            emitted_text="Replacement",
            persisted_ui_parts=[],
            replacement_plan=prepared.replacement_plan,
        )
    monkeypatch.undo()

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Original stale edit",
        "Answer 1: Original stale edit",
        "Concurrent answer",
    ]
