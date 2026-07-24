from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi import Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.requests import ClientDisconnect

import app.chat.streaming.response as response_module
import app.chat.runs.retained as retained_module
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.context.message_metadata_types import (
    CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION,
)
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatRunActiveError
from app.chat.repository import ChatRepository
from app.chat.routes import (
    RESUMABLE_STREAM_ID_HEADER,
    _project_edit_stream_command,
    _project_submit_stream_command,
    resume_chat_response_stream,
    stream_chat_response,
)
from app.chat.runs.commands import ExplicitEditSelections, OmittedEditSelections
from app.db.session import get_session_factory
from app.observability.models import ObservabilityEvent
from app.chat.runs.retained import (
    RetainedChatRunLimits,
    RetainedChatRunManager,
    RetainedChatRunOutcome,
)
from app.chat.schemas import ChatStreamRequest, ChatStreamSubmitRequest
from app.chat.streaming.protocol import (
    DataRagSourcesChunk,
    ErrorChunk,
    FinishChunk,
    FinishStepChunk,
    MessageMetadataChunk,
    ReasoningDeltaChunk,
    ReasoningEndChunk,
    ReasoningStartChunk,
    StartChunk,
    StartStepChunk,
    StreamChunk,
    TextDeltaChunk,
    TextEndChunk,
    TextStartChunk,
    ToolInputAvailableChunk,
    ToolOutputAvailableChunk,
    encode_ui_done,
    encode_ui_sse_chunk,
)
from app.chat.streaming.response import (
    ReaderStreamingResponse,
    ui_message_stream_headers,
)
from tests.app.chat_streaming_helpers import (
    _CountingStreamingChatModel,
    _FailingAgent,
    _GatedStreamingChatModel,
    _StreamingChatModel,
    _cancel_unsettled_task,
    _chunk_types,
    _create_chat_thread,
    _install_test_pdf_chat_agent,
    _message_stream_part,
    _ui_chunks,
)


_CONTRACT_FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "chat_ui_stream"


def _submit_body(
    thread_id: str,
    text: str,
    *,
    message_id=None,
    **extra,
) -> dict[str, object]:
    return {
        "id": thread_id,
        "trigger": "submit-message",
        "message": {
            "id": str(message_id or uuid4()),
            "role": "user",
            "parts": [{"type": "text", "text": text}],
        },
        "selections": [],
        "workspaceState": {
            "openDocumentIds": [],
            "activeDocumentId": None,
            "pageByDocumentId": {},
        },
        **extra,
    }


async def _new_thread(client, name: str) -> dict:
    project = (await client.post("/api/v1/projects", json={"name": name})).json()
    return await _create_chat_thread(client, project["id"])


async def _messages(client, thread_id: str) -> list[dict]:
    response = await client.get(f"/api/v1/chat/threads/{thread_id}/messages")
    assert response.status_code == 200
    return response.json()


async def _chat_stream_timing_events(
    session_factory: async_sessionmaker[AsyncSession],
    thread_id: UUID,
) -> list[ObservabilityEvent]:
    async with session_factory() as session:
        return list(
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.event_type == "chat.stream",
                    ObservabilityEvent.thread_id == thread_id,
                )
            )
        )


async def test_retained_submit_returns_raw_ai_sdk_stream_and_persists(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    thread = await _new_thread(client, "Request stream")
    human_id = uuid4()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body(thread["id"], "Direct", message_id=human_id),
        headers={"Origin": "http://localhost:3000"},
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-vercel-ai-ui-message-stream"] == "v1"
    assert (
        response.headers["access-control-expose-headers"] == RESUMABLE_STREAM_ID_HEADER
    )
    UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    assert _chunk_types(response.text) == [
        "start",
        "text-start",
        "text-delta",
        "text-end",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    chunks = _ui_chunks(response.text)
    assert chunks[-2] == {"type": "finish", "finishReason": "stop"}
    messages = await _messages(client, thread["id"])
    assert [(message["role"], message["content"]) for message in messages] == [
        (ChatMessageRole.human, "Direct"),
        (ChatMessageRole.ai, "Answer 1: Direct"),
    ]
    assert [message["metadata_json"] for message in messages] == [None, None]
    assert messages[0]["id"] == str(human_id)

    thread_id = UUID(thread["id"])
    async with session_factory() as session:
        persisted = await ChatRepository(session).list_messages(thread_id)
        human, assistant = persisted
        assert assistant.metadata_json is not None
        checkpoint = dict(assistant.metadata_json["canonical_checkpoint"])
        validated = await app.state.pdf_chat_checkpoint_history.resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=assistant,
        )
        assert validated.to_metadata() == checkpoint
        assert checkpoint["producer_assistant_run_id"] == messages[1]["id"]

        selection = {
            "document_id": str(uuid4()),
            "document_title": "Historical notes",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
            "text": "Persisted selection",
            "raw_pdf_text": "internal raw PDF text",
            "source_offsets": {"start": 1, "end": 20},
            "sentence_indices": [0],
            "statements": [{"statement_index": 0, "name": "Internal theorem"}],
            "selection_expansion": {
                "original_offsets": {"start": 1, "end": 20},
                "expanded_offsets": {"start": 0, "end": 30},
                "threshold": 0.8,
                "expanded_statement_indices": [0],
            },
        }
        human.metadata_json = {
            "message_schema_version": CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION,
            "selections": [selection],
            "project_document_events": [{"internal": True}],
        }
        assistant.metadata_json = {
            **assistant.metadata_json,
            "ui_parts": [
                {"type": "step-start", "prepared_run": {"internal": True}},
                {
                    "type": "tool-list_project_documents",
                    "toolCallId": "list-private",
                    "state": "output-available",
                    "input": {"prompt": "private prompt", "provider": "secret"},
                    "output": [
                        {
                            "id": "private-document",
                            "title": "Private document",
                            "status": "fully_indexed",
                            "stack": "private stack",
                        }
                    ],
                    "title": "Listing documents",
                    "checkpoint_id": "nested-checkpoint",
                    "turn_id": "nested-turn",
                    "producer_assistant_run_id": "nested-producer",
                },
                {
                    "type": "data-rag-sources",
                    "id": "retrieve-private",
                    "data": {
                        "toolCallId": "retrieve-private",
                        "sources": [
                            {
                                "sourceId": "private-document:chunk:private-chunk",
                                "sourceRef": "private-chunk",
                                "documentId": "private-document",
                                "documentRef": "D1",
                                "documentTitle": "Private document",
                                "chunkId": "private-chunk",
                                "citationId": "private-document:chunk:private-chunk",
                                "title": "Private document",
                                "pageIndices": [0],
                                "markdownStartLine": None,
                                "markdownEndLine": None,
                                "line_regions": [],
                                "pdf_regions": [],
                                "snippet": None,
                                "source_offsets": {"start": 1, "end": 20},
                            }
                        ],
                        "provider_payload": "private provider payload",
                    },
                },
            ],
            "citation_context": {"current_pdf_document_id": None},
            "prepared_run": {"internal": True},
        }
        await session.commit()

    public_messages = await _messages(client, thread["id"])
    assert [message["id"] for message in public_messages] == [
        str(human_id),
        messages[1]["id"],
    ]
    assert public_messages[0]["metadata_json"] == {
        "selections": [
            {
                "document_id": selection["document_id"],
                "document_title": "Historical notes",
                "pages": selection["pages"],
                "text": "Persisted selection",
            }
        ]
    }
    assert public_messages[1]["metadata_json"] == {
        "ui_parts": [
            {"type": "step-start"},
            {
                "type": "tool-list_project_documents",
                "toolCallId": "list-private",
                "state": "output-available",
                "input": {},
                "output": [
                    {
                        "id": "private-document",
                        "title": "Private document",
                        "status": "fully_indexed",
                    }
                ],
                "title": "Listing documents",
            },
            {
                "type": "data-rag-sources",
                "id": "retrieve-private",
                "data": {
                    "toolCallId": "retrieve-private",
                    "sources": [
                        {
                            "sourceId": "private-document:chunk:private-chunk",
                            "sourceRef": "private-chunk",
                            "documentId": "private-document",
                            "documentRef": "D1",
                            "documentTitle": "Private document",
                            "chunkId": "private-chunk",
                            "citationId": "private-document:chunk:private-chunk",
                            "title": "Private document",
                            "pageIndices": [0],
                            "markdownStartLine": None,
                            "markdownEndLine": None,
                            "line_regions": [],
                            "pdf_regions": [],
                            "snippet": None,
                        }
                    ],
                },
            },
        ],
        "citation_context": {"current_pdf_document_id": None},
    }
    public_payload = repr(public_messages)
    for internal_field in (
        "canonical_checkpoint",
        "checkpoint_id",
        "turn_id",
        "producer_assistant_run_id",
        "prepared_run",
        "project_document_events",
        "raw_pdf_text",
        "source_offsets",
        "sentence_indices",
        "statements",
        "selection_expansion",
        "nested-checkpoint",
        "nested-turn",
        "nested-producer",
        "private prompt",
        "private stack",
        "private provider payload",
    ):
        assert internal_field not in public_payload


async def test_edit_uses_original_target_and_reload_sends_stable_assistant_id(
    client,
    app,
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    thread = await _new_thread(client, "Direct actions")
    human_id = uuid4()
    initial = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body(thread["id"], "Original", message_id=human_id),
    )
    assert initial.status_code == 200
    initial_messages = await _messages(client, thread["id"])
    initial_assistant_id = initial_messages[-1]["id"]

    transient_edit_id = uuid4()
    edited = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body(
            thread["id"],
            "Edited",
            message_id=transient_edit_id,
            action={"type": "edit", "targetMessageId": str(human_id)},
        ),
    )
    assert edited.status_code == 200, edited.text
    edited_messages = await _messages(client, thread["id"])
    assert edited_messages[0]["id"] == str(human_id)
    assert edited_messages[0]["id"] != str(transient_edit_id)
    assert edited_messages[0]["content"] == "Edited"
    assert initial_assistant_id not in {message["id"] for message in edited_messages}
    edited_assistant_id = edited_messages[-1]["id"]

    reloaded = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json={
            "id": thread["id"],
            "trigger": "regenerate-message",
            "messageId": edited_assistant_id,
        },
    )
    assert reloaded.status_code == 200, reloaded.text
    reloaded_messages = await _messages(client, thread["id"])
    assert [message["id"] for message in reloaded_messages[:-1]] == [str(human_id)]
    assert reloaded_messages[-1]["id"] != edited_assistant_id


async def test_failed_edit_generation_preserves_the_original_transcript(
    client,
    app,
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    thread = await _new_thread(client, "Failed edit")
    human_id = uuid4()
    initial = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body(thread["id"], "Original", message_id=human_id),
    )
    assert initial.status_code == 200
    original_messages = await _messages(client, thread["id"])

    original_agent = app.state.pdf_chat_agent
    app.state.pdf_chat_agent = _FailingAgent("private edit failure")
    try:
        failed = await client.post(
            f"/api/v1/chat/threads/{thread['id']}/stream",
            json=_submit_body(
                thread["id"],
                "Edited",
                action={"type": "edit", "targetMessageId": str(human_id)},
            ),
        )
    finally:
        app.state.pdf_chat_agent = original_agent

    assert failed.status_code == 200
    assert _ui_chunks(failed.text)[-2:] == [
        {"type": "error", "errorText": "The assistant response failed."},
        "[DONE]",
    ]
    assert await _messages(client, thread["id"]) == original_messages


async def test_post_header_failure_emits_error_then_done_and_retry_uses_sql(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    thread = await _new_thread(client, "Direct retry")
    sensitive_failure = (
        "private prompt sentinel | provider response sentinel | tool payload sentinel"
    )
    original_agent = app.state.pdf_chat_agent
    app.state.pdf_chat_agent = _FailingAgent(sensitive_failure)
    try:
        failed = await client.post(
            f"/api/v1/chat/threads/{thread['id']}/stream",
            json=_submit_body(thread["id"], "Retry me"),
        )
    finally:
        app.state.pdf_chat_agent = original_agent

    assert failed.status_code == 200
    assert _ui_chunks(failed.text)[-2:] == [
        {"type": "error", "errorText": "The assistant response failed."},
        "[DONE]",
    ]
    assert "finish" not in _chunk_types(failed.text)
    timing_events = await _chat_stream_timing_events(
        session_factory,
        UUID(thread["id"]),
    )
    assert len(timing_events) == 1
    timing = timing_events[0]
    assert timing.status == "failed"
    assert timing.message == "PDF chat stream delivery failed."
    assert timing.error_type == "RuntimeError"
    assert timing.error_message is None
    assert timing.payload_json == {"status": "failed"}
    assert sensitive_failure not in repr(vars(timing))
    failed_resume = await client.get(
        f"/api/v1/chat/threads/{thread['id']}/streams/"
        f"{failed.headers[RESUMABLE_STREAM_ID_HEADER]}"
    )
    assert failed_resume.status_code == 204
    assert failed_resume.content == b""
    unanswered = await _messages(client, thread["id"])
    assert [message["role"] for message in unanswered] == [ChatMessageRole.human]

    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    retried = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json={
            "id": thread["id"],
            "trigger": "regenerate-message",
            "messageId": unanswered[0]["id"],
        },
    )
    assert retried.status_code == 200, retried.text
    assert _chunk_types(retried.text)[-2:] == ["finish", "[DONE]"]
    assert [message["role"] for message in await _messages(client, thread["id"])] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
    ]


async def test_pre_commit_retained_delivery_limit_and_timing_settle_as_failed(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await app.state.retained_chat_run_manager.shutdown()
    failure_contract = (
        encode_ui_sse_chunk(ErrorChunk(errorText="The assistant response failed."))
        + encode_ui_done()
    ).encode()
    manager = RetainedChatRunManager(
        app.state.chat_mutation_authority,
        limits=RetainedChatRunLimits(max_stream_bytes=len(failure_contract)),
    )
    app.state.retained_chat_run_manager = manager
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    thread = await _new_thread(client, "Retained buffer timing")
    sensitive_content = (
        "private prompt sentinel | provider response sentinel | tool payload sentinel"
    )

    response = await _direct_stream_response(
        app,
        _submit_body(thread["id"], sensitive_content),
    )
    stream_id = UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    body = b"".join([chunk async for chunk in response.body_iterator])
    run = manager._runs_by_stream[stream_id]

    assert body == failure_contract
    assert not run.execution.durable_commit_won
    assert run.execution.delivery_terminal is not None
    assert run.execution.delivery_terminal.outcome is RetainedChatRunOutcome.FAILED
    assert (
        await manager.cancel(
            thread_id=UUID(thread["id"]),
            stream_id=stream_id,
        )
        is RetainedChatRunOutcome.FAILED
    )
    timing_events = await _chat_stream_timing_events(
        session_factory,
        UUID(thread["id"]),
    )
    assert len(timing_events) == 1
    timing = timing_events[0]
    assert timing.request_id == f"req-{thread['id']}"
    assert timing.status == "failed"
    assert timing.error_type == "_RetainedBufferLimitError"
    assert timing.error_message is None
    assert timing.payload_json == {"status": "failed"}
    assert sensitive_content not in repr(vars(timing))


async def test_post_commit_retained_delivery_limit_preserves_canonical_assistant(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    thread = await _new_thread(client, "Post-commit retained delivery limit")
    thread_id = UUID(thread["id"])
    human_id = uuid4()
    prompt = "private prompt sentinel"
    provider_detail = "provider response sentinel"
    tool_detail = "tool payload sentinel"
    raw_exception_detail = "raw exception sentinel"
    expected_answer = f"Answer 1: {prompt}"
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    manager = app.state.retained_chat_run_manager
    failure_contract = (
        encode_ui_sse_chunk(ErrorChunk(errorText="The assistant response failed."))
        + encode_ui_done()
    ).encode()
    post_commit_append_blocked = asyncio.Event()
    stop_started = asyncio.Event()
    release_append = asyncio.Event()
    original_append = manager._append
    original_log = retained_module._log_retained_lifecycle
    app_logger = logging.getLogger("app")
    app_logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger="app.chat.runs.retained")

    async def overflow_first_post_commit_append(run: Any, chunk: bytes) -> None:
        if (
            run.thread_id == thread_id
            and run.execution.durable_commit_won
            and not post_commit_append_blocked.is_set()
        ):
            manager._limits = RetainedChatRunLimits(
                max_stream_bytes=run.byte_count + len(failure_contract)
            )
            post_commit_append_blocked.set()
            await release_append.wait()
        await original_append(run, chunk)

    def observed_log(**fields: Any) -> None:
        if fields["event"] == "stop_requested" and fields.get("thread_id") == thread_id:
            stop_started.set()
        original_log(**fields)

    monkeypatch.setattr(manager, "_append", overflow_first_post_commit_append)
    monkeypatch.setattr(retained_module, "_log_retained_lifecycle", observed_log)
    response = await _direct_stream_response(
        app,
        _submit_body(thread["id"], prompt, message_id=human_id),
    )
    stream_id = UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    stop_task: asyncio.Task[Any] | None = None
    try:
        await asyncio.wait_for(post_commit_append_blocked.wait(), timeout=1)
        run = manager._runs_by_stream[stream_id]
        assert run.execution.durable_commit_won
        assert run.execution.delivery_terminal is None
        pre_commit_body = b"".join(run.chunks).decode()
        assert _chunk_types(pre_commit_body) == [
            "start",
            "text-start",
            "text-delta",
            "text-end",
        ]

        stop_url = f"/api/v1/chat/threads/{thread['id']}/streams/{stream_id}"
        stop_task = asyncio.create_task(
            client.delete(
                stop_url,
                headers={"X-Request-ID": "req-stop-after-commit-overflow"},
            )
        )
        await asyncio.wait_for(stop_started.wait(), timeout=1)
        assert not stop_task.done()
        assert run.task is not None
        assert run.task.cancelling() == 0

        release_append.set()
        stopped = await asyncio.wait_for(stop_task, timeout=1)
        assert stopped.status_code == 204
        assert run.execution.durable_commit_won
        assert run.execution.delivery_terminal is not None
        assert run.execution.delivery_terminal.outcome is RetainedChatRunOutcome.FAILED
        assert run.delivery_outcome is RetainedChatRunOutcome.FAILED

        retained_body = b"".join(
            [chunk async for chunk in response.body_iterator]
        ).decode()
        assert retained_body.startswith(pre_commit_body)
        assert retained_body.encode().endswith(failure_contract)
        assert _chunk_types(retained_body) == [
            "start",
            "text-start",
            "text-delta",
            "text-end",
            "error",
            "[DONE]",
        ]
        assert _ui_chunks(retained_body)[-2:] == [
            {"type": "error", "errorText": "The assistant response failed."},
            "[DONE]",
        ]
        assert "message-metadata" not in _chunk_types(retained_body)
        assert "finish" not in _chunk_types(retained_body)

        canonical_messages = await _messages(client, thread["id"])
        assert [
            (message["id"], message["role"], message["content"])
            for message in canonical_messages
        ] == [
            (str(human_id), ChatMessageRole.human, prompt),
            (canonical_messages[1]["id"], ChatMessageRole.ai, expected_answer),
        ]
        assistant_id = UUID(canonical_messages[1]["id"])
        async with session_factory() as session:
            persisted = await ChatRepository(session).list_messages(thread_id)
            assert len(persisted) == 2
            human, assistant = persisted
            assert human.id == human_id
            assert assistant.id == assistant_id
            assert assistant.metadata_json is not None
            checkpoint = dict(assistant.metadata_json["canonical_checkpoint"])
            validated = (
                await app.state.pdf_chat_checkpoint_history.resolve_canonical_head(
                    thread_id=thread_id,
                    assistant_message=assistant,
                )
            )
            assert validated.to_metadata() == checkpoint
            assert checkpoint["producer_assistant_run_id"] == str(assistant_id)

        timing_events = await _chat_stream_timing_events(session_factory, thread_id)
        assert len(timing_events) == 1
        timing = timing_events[0]
        assert timing.status == "failed"
        assert timing.message == "PDF chat stream delivery failed."
        assert timing.error_type == "_RetainedBufferLimitError"
        assert timing.error_message is None
        assert timing.payload_json == {"status": "failed"}

        terminal = await client.get(stop_url)
        assert terminal.status_code == 204
        assert terminal.content == b""
        refetched = await _messages(client, thread["id"])
        assert refetched == canonical_messages

        sensitive_details = (
            prompt,
            provider_detail,
            tool_detail,
            raw_exception_detail,
        )
        public_error_bytes = retained_body.encode()[-len(failure_contract) :]
        timing_repr = repr(vars(timing))
        retained_logs = "\n".join(
            record.getMessage()
            for record in caplog.records
            if record.name.startswith("app.chat.runs.retained")
        )
        settled_records = [
            record
            for record in caplog.records
            if getattr(record, "chat_lifecycle_event", None) == "settled"
            and getattr(record, "stream_id", None) == stream_id
        ]
        assert len(settled_records) == 1
        assert settled_records[0].delivery_outcome == "failed"
        assert settled_records[0].durable_commit_won is True
        for detail in sensitive_details:
            assert detail.encode() not in public_error_bytes
            assert detail not in timing_repr
            assert detail not in retained_logs
    finally:
        app_logger.removeHandler(caplog.handler)
        release_append.set()
        if stop_task is not None and not stop_task.done():
            await _cancel_unsettled_task(stop_task)
        if stop_task is not None and stop_task.done() and not stop_task.cancelled():
            stop_task.exception()
        await response.body_iterator.aclose()


async def test_stream_rejects_route_identity_and_stale_explicit_reload_target(
    client,
    app,
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    thread = await _new_thread(client, "Direct targets")
    wrong_thread = await _new_thread(client, "Wrong target")

    mismatched = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body(wrong_thread["id"], "Wrong scope"),
    )
    assert mismatched.status_code == 422

    foreign_submit = await client.post(
        f"/api/v1/chat/threads/{wrong_thread['id']}/stream",
        json=_submit_body(wrong_thread["id"], "Foreign canonical turn"),
    )
    assert foreign_submit.status_code == 200
    foreign_messages = await _messages(client, wrong_thread["id"])

    submitted = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body(thread["id"], "Canonical"),
    )
    assert submitted.status_code == 200
    canonical_messages = await _messages(client, thread["id"])

    foreign = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json={
            "id": thread["id"],
            "trigger": "regenerate-message",
            "messageId": foreign_messages[-1]["id"],
        },
    )
    assert foreign.status_code == 409

    reloaded = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json={
            "id": thread["id"],
            "trigger": "regenerate-message",
            "messageId": canonical_messages[-1]["id"],
        },
    )
    assert reloaded.status_code == 200
    replaced_messages = await _messages(client, thread["id"])
    assert replaced_messages[-1]["id"] != canonical_messages[-1]["id"]

    stale = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json={
            "id": thread["id"],
            "trigger": "regenerate-message",
            "messageId": canonical_messages[-1]["id"],
        },
    )
    assert stale.status_code == 409
    assert await _messages(client, thread["id"]) == replaced_messages

    missing = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json={"id": thread["id"], "trigger": "regenerate-message"},
    )
    assert missing.status_code == 422


def test_stream_request_schema_requires_wire_discriminators() -> None:
    schema = ChatStreamRequest.model_json_schema()
    definitions = schema["$defs"]

    assert schema["discriminator"]["propertyName"] == "trigger"
    assert "messageId" in definitions["ChatStreamRegenerateRequest"]["required"]
    assert "messageId" not in definitions["ChatStreamSubmitRequest"]["properties"]
    assert "type" in definitions["PdfChatTextPartRequest"]["required"]
    assert "type" in definitions["ChatStreamEditActionRequest"]["required"]


def test_stream_projection_preserves_submit_and_edit_selection_intent() -> None:
    thread_id = str(uuid4())
    omitted_body = _submit_body(thread_id, "Reuse historical context")
    omitted_body.pop("selections")
    target_message_id = str(uuid4())
    omitted_body["action"] = {
        "type": "edit",
        "targetMessageId": target_message_id,
    }
    explicit_empty_body = _submit_body(thread_id, "Replace context")
    explicit_empty_body["action"] = {
        "type": "edit",
        "targetMessageId": target_message_id,
    }

    omitted = ChatStreamRequest.model_validate(omitted_body).root
    explicit_empty = ChatStreamRequest.model_validate(explicit_empty_body).root
    submit = ChatStreamRequest.model_validate(
        _submit_body(thread_id, "New question")
    ).root

    assert isinstance(omitted, ChatStreamSubmitRequest)
    assert isinstance(explicit_empty, ChatStreamSubmitRequest)
    assert isinstance(submit, ChatStreamSubmitRequest)
    omitted_intent = _project_edit_stream_command(omitted).selection_intent
    explicit_empty_intent = _project_edit_stream_command(
        explicit_empty
    ).selection_intent
    assert isinstance(omitted_intent, OmittedEditSelections)
    assert isinstance(explicit_empty_intent, ExplicitEditSelections)
    assert explicit_empty_intent.selections == ()
    assert _project_submit_stream_command(submit).selections == ()


def test_stream_projection_preserves_two_ordered_submit_and_edit_selections() -> None:
    thread_id = str(uuid4())
    first_document_id = uuid4()
    second_document_id = uuid4()
    selections = [
        {
            "document_id": str(first_document_id),
            "pages": [
                {
                    "page_index": 2,
                    "rects": [{"x0": 1, "y0": 2, "x1": 30, "y1": 40}],
                }
            ],
            "text": "first theorem",
            "raw_pdf_text": "raw first theorem",
            "source_offsets": {"start": 3, "end": 16},
        },
        {
            "document_id": str(second_document_id),
            "pages": [
                {
                    "page_index": 5,
                    "rects": [{"x0": 4, "y0": 6, "x1": 44, "y1": 66}],
                }
            ],
            "text": "second corollary",
            "sentence_indices": [1, 3],
        },
    ]
    submit_body = _submit_body(thread_id, "Compare selections")
    submit_body["selections"] = selections
    edit_body = _submit_body(thread_id, "Revise comparison")
    edit_body["selections"] = selections
    edit_body["action"] = {
        "type": "edit",
        "targetMessageId": str(uuid4()),
    }

    submit = ChatStreamRequest.model_validate(submit_body).root
    edit = ChatStreamRequest.model_validate(edit_body).root

    assert isinstance(submit, ChatStreamSubmitRequest)
    assert isinstance(edit, ChatStreamSubmitRequest)
    submit_command = _project_submit_stream_command(submit)
    edit_command = _project_edit_stream_command(edit)
    assert submit_command.selections == tuple(submit.selections)
    assert isinstance(edit_command.selection_intent, ExplicitEditSelections)
    assert edit_command.selection_intent.selections == tuple(edit.selections)
    assert [selection.document_id for selection in submit_command.selections] == [
        first_document_id,
        second_document_id,
    ]
    assert submit_command.selections[0].pages[0].page_index == 2
    assert submit_command.selections[0].pages[0].rects[0].x1 == 30
    assert submit_command.selections[0].text == "first theorem"
    assert submit_command.selections[0].raw_pdf_text == "raw first theorem"
    assert submit_command.selections[0].source_offsets is not None
    assert submit_command.selections[0].source_offsets.start == 3
    assert submit_command.selections[1].pages[0].page_index == 5
    assert submit_command.selections[1].sentence_indices == [1, 3]


@pytest.mark.parametrize("required_field", ["message", "workspaceState"])
async def test_stream_route_requires_submit_context(
    client,
    required_field: str,
) -> None:
    thread = await _new_thread(client, f"Missing submit {required_field}")
    body = _submit_body(thread["id"], "Incomplete submit")
    del body[required_field]

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=body,
    )

    assert response.status_code == 422


@pytest.mark.parametrize("message_id", [None, "00000000-0000-0000-0000-000000000001"])
async def test_stream_route_rejects_native_submit_message_id(
    client,
    message_id: str | None,
) -> None:
    thread = await _new_thread(client, "Forbidden native submit message ID")
    body = _submit_body(thread["id"], "Strict submit")
    body["messageId"] = message_id

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=body,
    )

    assert response.status_code == 422


@pytest.mark.parametrize("missing_discriminator", ["text", "edit"])
async def test_stream_route_rejects_missing_wire_discriminator(
    client,
    missing_discriminator: str,
) -> None:
    thread = await _new_thread(client, f"Missing {missing_discriminator} discriminator")
    body = _submit_body(thread["id"], "Strict boundary")
    if missing_discriminator == "text":
        del body["message"]["parts"][0]["type"]  # type: ignore[index]
    else:
        body["action"] = {"targetMessageId": str(uuid4())}

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=body,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("message", None),
        (
            "message",
            {
                "id": "00000000-0000-0000-0000-000000000001",
                "role": "user",
                "parts": [{"type": "text", "text": "Ignored"}],
            },
        ),
        (
            "action",
            {
                "type": "edit",
                "targetMessageId": "00000000-0000-0000-0000-000000000001",
            },
        ),
        ("action", None),
        (
            "workspaceState",
            {
                "openDocumentIds": [],
                "activeDocumentId": None,
                "pageByDocumentId": {},
            },
        ),
        ("workspaceState", None),
        ("selections", []),
        ("selections", None),
    ],
)
async def test_stream_route_rejects_regeneration_submission_context(
    client,
    field: str,
    value: object,
) -> None:
    thread = await _new_thread(client, f"Forbidden regeneration {field}")

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json={
            "id": thread["id"],
            "trigger": "regenerate-message",
            "messageId": str(uuid4()),
            field: value,
        },
    )

    assert response.status_code == 422


def _success_contract_chunks() -> list[StreamChunk]:
    return [
        StartChunk(
            messageId="assistant-stable",
            messageMetadata={"backend_message_id": "assistant-stable"},
        ),
        TextStartChunk(id="text-assistant-stable"),
        TextDeltaChunk(id="text-assistant-stable", delta="Answer"),
        TextEndChunk(id="text-assistant-stable"),
        ReasoningStartChunk(id="reasoning-assistant-stable"),
        ReasoningDeltaChunk(id="reasoning-assistant-stable", delta="Checking"),
        ReasoningEndChunk(id="reasoning-assistant-stable"),
        StartStepChunk(),
        ToolInputAvailableChunk(
            toolCallId="tool-1",
            toolName="statement_search",
            input={"query": "lemma"},
            title="Search statements",
        ),
        ToolOutputAvailableChunk(
            toolCallId="tool-1",
            output={"name": "Lemma 1"},
        ),
        DataRagSourcesChunk(
            id="sources-1",
            data={
                "toolCallId": "tool-1",
                "sources": [
                    {
                        "sourceId": "doc-1:chunk:chunk-1",
                        "sourceRef": "chunk-1",
                        "documentId": "doc-1",
                        "documentRef": "D1",
                        "documentTitle": "Notes",
                        "chunkId": "chunk-1",
                        "citationId": "doc-1:chunk:chunk-1",
                        "title": "Notes",
                        "pageIndices": [0],
                        "markdownStartLine": 10,
                        "markdownEndLine": 12,
                        "line_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                        "pdf_regions": [{"page_index": 0, "bbox_2d": [5, 6, 7, 8]}],
                        "snippet": "Lemma source",
                    }
                ],
            },
        ),
        FinishStepChunk(),
        MessageMetadataChunk(
            messageMetadata={"backend_message_id": "assistant-stable"}
        ),
        FinishChunk(finishReason="stop"),
    ]


def _contract_stream_bytes(chunks: list[StreamChunk]) -> bytes:
    return (
        "".join(encode_ui_sse_chunk(chunk) for chunk in chunks) + encode_ui_done()
    ).encode()


def test_typed_chunk_encoder_preserves_wire_shape_and_rejects_raw_mappings() -> None:
    assert (
        encode_ui_sse_chunk(
            StartChunk(messageId="assistant-stable", messageMetadata=None)
        )
        == 'data: {"type":"start","messageId":"assistant-stable"}\n\n'
    )

    raw_chunk: Any = {"type": "finish", "finishReason": "stop"}
    with pytest.raises(AttributeError, match="model_dump_json"):
        encode_ui_sse_chunk(raw_chunk)


def _replayed_contract_chunks() -> list[StreamChunk]:
    return [
        StartChunk(
            messageId="assistant-replayed",
            messageMetadata={"backend_message_id": "assistant-replayed"},
        ),
        TextStartChunk(id="text-assistant-replayed"),
        TextDeltaChunk(id="text-assistant-replayed", delta="Replay π"),
        TextEndChunk(id="text-assistant-replayed"),
        MessageMetadataChunk(
            messageMetadata={"backend_message_id": "assistant-replayed"}
        ),
        FinishChunk(finishReason="stop"),
    ]


def test_cross_language_ui_stream_fixtures_are_python_serializer_output() -> None:
    success = _contract_stream_bytes(_success_contract_chunks())
    replayed = _contract_stream_bytes(_replayed_contract_chunks())
    error = _contract_stream_bytes(
        [
            StartChunk(messageId="assistant-failed"),
            ErrorChunk(errorText="The assistant response failed."),
        ]
    )

    assert (_CONTRACT_FIXTURES / "success.sse").read_bytes() == success
    assert (_CONTRACT_FIXTURES / "replayed-success.sse").read_bytes() == replayed
    assert (_CONTRACT_FIXTURES / "error.sse").read_bytes() == error

    contract = json.loads((_CONTRACT_FIXTURES / "contract.json").read_text())
    utf8_split = replayed.index("π".encode()) + 1
    finish_split = replayed.index(b"[DONE]") + len(b"[DO")
    assert contract == {
        "resume": {
            "method": "GET",
            "path": "/api/v1/chat/threads/thread-contract/streams/stream-contract",
        },
        "headers": {
            "stream_id": RESUMABLE_STREAM_ID_HEADER,
            "ui_message_stream": "x-vercel-ai-ui-message-stream",
            "ui_message_stream_version": ui_message_stream_headers()[
                "X-Vercel-AI-UI-Message-Stream"
            ],
        },
        "replayed_success_split_offsets": [utf8_split, finish_split],
    }


class _ControlledGateAgent:
    def __init__(self) -> None:
        self.started: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.closed: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.release: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.calls: defaultdict[str, int] = defaultdict(int)
        self.call_started: defaultdict[tuple[str, int], asyncio.Event] = defaultdict(
            asyncio.Event
        )
        self.call_closed: defaultdict[tuple[str, int], asyncio.Event] = defaultdict(
            asyncio.Event
        )

    async def astream(
        self,
        agent_input: PdfTurnAgentInput,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> AsyncIterator[dict]:
        del agent_input, context, stream_mode, version
        thread_id = config["metadata"]["chat_thread_id"]
        self.calls[thread_id] += 1
        call_number = self.calls[thread_id]
        self.call_started[(thread_id, call_number)].set()
        self.started[thread_id].set()
        try:
            await self.release[thread_id].wait()
        finally:
            self.call_closed[(thread_id, call_number)].set()
            self.closed[thread_id].set()
        if False:
            yield {}


class _YieldThenGateAgent(_ControlledGateAgent):
    async def astream(
        self,
        agent_input: PdfTurnAgentInput,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> AsyncIterator[dict]:
        del agent_input, context, stream_mode, version
        thread_id = config["metadata"]["chat_thread_id"]
        self.calls[thread_id] += 1
        call_number = self.calls[thread_id]
        self.call_started[(thread_id, call_number)].set()
        self.started[thread_id].set()
        try:
            yield _message_stream_part("partial")
            await self.release[thread_id].wait()
        finally:
            self.call_closed[(thread_id, call_number)].set()
            self.closed[thread_id].set()


class _CountingResponseBody:
    def __init__(
        self,
        *,
        chunks: tuple[bytes, ...] = (),
        iteration_error: BaseException | None = None,
        close_error: BaseException | None = None,
    ) -> None:
        self._chunks = iter(chunks)
        self._iteration_error = iteration_error
        self._close_error = close_error
        self.close_calls = 0

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        try:
            return next(self._chunks)
        except StopIteration:
            if self._iteration_error is not None:
                raise self._iteration_error
            raise StopAsyncIteration

    async def aclose(self) -> None:
        self.close_calls += 1
        if self._close_error is not None:
            raise self._close_error


async def _direct_stream_response(app, body: dict[str, object]):
    request = Request({"type": "http", "app": app, "headers": []})
    request.state.request_id = f"req-{body['id']}"
    async with get_session_factory()() as session:
        return await stream_chat_response(
            thread_id=UUID(str(body["id"])),
            payload=ChatStreamRequest.model_validate(body),
            request=request,
            session=session,
        )


def _direct_request(app, *, request_id: str = "req-lifecycle") -> Request:
    request = Request({"type": "http", "app": app, "headers": []})
    request.state.request_id = request_id
    return request


async def _never_receive():
    await asyncio.Event().wait()


async def _discard_send(_message) -> None:
    return None


def _serve_direct_response(response) -> asyncio.Task[None]:
    scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
    return asyncio.create_task(response(scope, _never_receive, _discard_send))


async def test_reader_response_closes_completed_body_exactly_once() -> None:
    body = _CountingResponseBody(chunks=(b"complete",))
    response = ReaderStreamingResponse(body)

    await response(
        {"type": "http", "asgi": {"spec_version": "2.4"}},
        _never_receive,
        _discard_send,
    )

    assert body.close_calls == 1


async def test_reader_response_preserves_send_disconnect_when_cleanup_fails() -> None:
    body = _CountingResponseBody(
        chunks=(b"started",),
        close_error=RuntimeError("cleanup failed"),
    )
    response = ReaderStreamingResponse(body)

    async def disconnected_send(message) -> None:
        if message["type"] == "http.response.body":
            raise OSError("disconnected")

    with pytest.raises(ClientDisconnect):
        await response(
            {"type": "http", "asgi": {"spec_version": "2.4"}},
            _never_receive,
            disconnected_send,
        )

    assert body.close_calls == 1


async def test_reader_response_preserves_body_failure_when_cleanup_fails() -> None:
    producer_error = RuntimeError("producer failed")
    body = _CountingResponseBody(
        iteration_error=producer_error,
        close_error=RuntimeError("cleanup failed"),
    )
    response = ReaderStreamingResponse(body)

    with pytest.raises(RuntimeError, match="producer failed") as raised:
        await response(
            {"type": "http", "asgi": {"spec_version": "2.4"}},
            _never_receive,
            _discard_send,
        )

    assert raised.value is producer_error
    assert body.close_calls == 1


async def test_resume_route_replays_active_bytes_and_terminal_ids_miss(
    client,
    app,
) -> None:
    thread = await _new_thread(client, "Resume route")
    model = _GatedStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    original = await _direct_stream_response(
        app,
        _submit_body(thread["id"], "Resume me"),
    )
    stream_id = UUID(original.headers[RESUMABLE_STREAM_ID_HEADER])
    original_sent: list[bytes] = []
    original_started = asyncio.Event()

    async def capture_original(message) -> None:
        if message["type"] != "http.response.body":
            return
        body = message.get("body", b"")
        if body:
            original_sent.append(body)
            original_started.set()

    original_task = asyncio.create_task(
        original(
            {"type": "http", "asgi": {"spec_version": "2.4"}},
            _never_receive,
            capture_original,
        )
    )
    await asyncio.wait_for(original_started.wait(), timeout=1)

    wrong_thread = await resume_chat_response_stream(
        thread_id=uuid4(),
        stream_id=stream_id,
        request=_direct_request(app),
    )
    unknown = await resume_chat_response_stream(
        thread_id=UUID(thread["id"]),
        stream_id=uuid4(),
        request=_direct_request(app),
    )
    assert wrong_thread.status_code == 204
    assert unknown.status_code == 204
    assert wrong_thread.body == b""
    assert unknown.body == b""

    resumed = await resume_chat_response_stream(
        thread_id=UUID(thread["id"]),
        stream_id=stream_id,
        request=_direct_request(app, request_id="req-resume"),
    )
    assert isinstance(resumed, ReaderStreamingResponse)
    assert resumed.status_code == 200
    assert resumed.headers["x-vercel-ai-ui-message-stream"] == "v1"
    resumed_sent: list[bytes] = []

    async def capture_send(message) -> None:
        if message["type"] == "http.response.body":
            body = message.get("body", b"")
            if body:
                resumed_sent.append(body)

    resumed_task = asyncio.create_task(
        resumed(
            {"type": "http", "asgi": {"spec_version": "2.4"}},
            _never_receive,
            capture_send,
        )
    )
    model.release["Resume me"].set()
    await asyncio.wait_for(
        asyncio.gather(original_task, resumed_task),
        timeout=1,
    )
    original_body = b"".join(original_sent)
    replay_body = b"".join(resumed_sent)
    assert replay_body == original_body
    replay = replay_body.decode()
    assert _chunk_types(replay) == [
        "start",
        "text-start",
        "text-delta",
        "text-end",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    assert model.calls["Resume me"] == 1
    assert [message["role"] for message in await _messages(client, thread["id"])] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
    ]

    settled = await resume_chat_response_stream(
        thread_id=UUID(thread["id"]),
        stream_id=stream_id,
        request=_direct_request(app),
    )
    assert settled.status_code == 204
    assert settled.body == b""


async def test_producer_completes_and_persists_without_an_attached_consumer(
    client,
    app,
) -> None:
    thread = await _new_thread(client, "Detached completion")
    model = _GatedStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    response = await _direct_stream_response(
        app,
        _submit_body(thread["id"], "Finish detached"),
    )
    stream_id = UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    await asyncio.wait_for(model.started[("Finish detached", 1)].wait(), timeout=1)
    await response.body_iterator.aclose()

    model.release["Finish detached"].set()

    async def wait_for_settlement() -> None:
        while await app.state.retained_chat_run_manager.is_thread_active(
            UUID(thread["id"])
        ):
            await asyncio.sleep(0)

    await asyncio.wait_for(wait_for_settlement(), timeout=1)
    messages = await _messages(client, thread["id"])
    assert [(message["role"], message["content"]) for message in messages] == [
        (ChatMessageRole.human, "Finish detached"),
        (ChatMessageRole.ai, "partial"),
    ]
    missed = await client.get(
        f"/api/v1/chat/threads/{thread['id']}/streams/{stream_id}"
    )
    assert missed.status_code == 204
    assert missed.content == b""


async def test_expired_stream_id_resumes_with_no_content(client, app) -> None:
    await app.state.retained_chat_run_manager.shutdown()
    manager = RetainedChatRunManager(
        app.state.chat_mutation_authority,
        limits=RetainedChatRunLimits(terminal_ttl_seconds=0),
    )
    app.state.retained_chat_run_manager = manager
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    thread = await _new_thread(client, "Expired stream")

    completed = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body(thread["id"], "Expire me"),
    )
    assert completed.status_code == 200
    stream_id = UUID(completed.headers[RESUMABLE_STREAM_ID_HEADER])
    await manager.prune()
    assert stream_id not in manager._runs_by_stream

    expired = await client.get(
        f"/api/v1/chat/threads/{thread['id']}/streams/{stream_id}"
    )
    assert expired.status_code == 204
    assert expired.content == b""


async def test_stop_route_is_idempotent_and_stale_id_cannot_cancel_retry(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    thread = await _new_thread(client, "Exact Stop")
    agent = _ControlledGateAgent()
    app.state.pdf_chat_agent = agent
    original = await _direct_stream_response(
        app,
        _submit_body(thread["id"], "Stop me"),
    )
    old_stream_id = UUID(original.headers[RESUMABLE_STREAM_ID_HEADER])
    await asyncio.wait_for(agent.call_started[(thread["id"], 1)].wait(), timeout=1)
    await original.body_iterator.aclose()
    resumed = await resume_chat_response_stream(
        thread_id=UUID(thread["id"]),
        stream_id=old_stream_id,
        request=_direct_request(app, request_id="req-resume-before-stop"),
    )
    assert isinstance(resumed, ReaderStreamingResponse)
    assert await anext(resumed.body_iterator)
    await resumed.body_iterator.aclose()

    stop_url = f"/api/v1/chat/threads/{thread['id']}/streams/{old_stream_id}"
    stopped = await client.delete(stop_url, headers={"X-Request-ID": "req-stop"})
    repeated = await client.delete(
        stop_url,
        headers={"X-Request-ID": "req-stop-repeat"},
    )
    assert stopped.status_code == repeated.status_code == 204
    timing_events = await _chat_stream_timing_events(
        session_factory,
        UUID(thread["id"]),
    )
    assert len(timing_events) == 1
    timing = timing_events[0]
    assert timing.request_id == f"req-{thread['id']}"
    assert timing.request_id not in {
        "req-resume-before-stop",
        "req-stop",
        "req-stop-repeat",
    }
    assert timing.parent_request_id is None
    assert timing.status == "cancelled"
    assert timing.error_type == "CancelledError"
    assert timing.error_message is None
    assert [message["role"] for message in await _messages(client, thread["id"])] == [
        ChatMessageRole.human
    ]
    missed = await resume_chat_response_stream(
        thread_id=UUID(thread["id"]),
        stream_id=old_stream_id,
        request=_direct_request(app),
    )
    assert missed.status_code == 204

    unanswered = await _messages(client, thread["id"])
    retry = await _direct_stream_response(
        app,
        {
            "id": thread["id"],
            "trigger": "regenerate-message",
            "messageId": unanswered[-1]["id"],
        },
    )
    new_stream_id = UUID(retry.headers[RESUMABLE_STREAM_ID_HEADER])
    await asyncio.wait_for(agent.call_started[(thread["id"], 2)].wait(), timeout=1)
    await retry.body_iterator.aclose()

    await client.delete(
        stop_url,
        headers={"X-Request-ID": "req-stale-stop"},
    )
    assert await app.state.retained_chat_run_manager.is_thread_active(
        UUID(thread["id"])
    )
    assert not agent.call_closed[(thread["id"], 2)].is_set()
    await client.delete(
        f"/api/v1/chat/threads/{thread['id']}/streams/{new_stream_id}",
        headers={"X-Request-ID": "req-new-stop"},
    )


async def test_stop_during_canonical_persistence_commits_one_complete_assistant(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch,
) -> None:
    thread = await _new_thread(client, "Stop persistence race")
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    persistence_started = asyncio.Event()
    release_persistence = asyncio.Event()
    stop_requested = asyncio.Event()
    original_persist = response_module.persist_assistant_message
    original_log = retained_module._log_retained_lifecycle

    async def gated_persist(**kwargs: Any) -> None:
        persistence_started.set()
        await release_persistence.wait()
        await original_persist(**kwargs)

    def observed_log(**fields: Any) -> None:
        if fields["event"] == "stop_requested":
            stop_requested.set()
        original_log(**fields)

    monkeypatch.setattr(response_module, "persist_assistant_message", gated_persist)
    monkeypatch.setattr(retained_module, "_log_retained_lifecycle", observed_log)
    response = await _direct_stream_response(
        app,
        _submit_body(thread["id"], "Commit despite Stop"),
    )
    stream_id = UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    response_task = _serve_direct_response(response)
    await asyncio.wait_for(persistence_started.wait(), timeout=1)

    stop_task = asyncio.create_task(
        client.delete(
            f"/api/v1/chat/threads/{thread['id']}/streams/{stream_id}",
            headers={"X-Request-ID": "req-stop-during-persist"},
        )
    )
    await stop_requested.wait()
    assert not stop_task.done()
    release_persistence.set()
    stopped = await asyncio.wait_for(stop_task, timeout=1)
    await asyncio.wait_for(response_task, timeout=1)

    assert stopped.status_code == 204
    timing_events = await _chat_stream_timing_events(
        session_factory,
        UUID(thread["id"]),
    )
    assert len(timing_events) == 1
    timing = timing_events[0]
    assert timing.request_id == f"req-{thread['id']}"
    assert timing.request_id != "req-stop-during-persist"
    assert timing.status == "completed"
    assert timing.error_type is None
    assert timing.error_message is None
    messages = await _messages(client, thread["id"])
    assert [(message["role"], message["content"]) for message in messages] == [
        (ChatMessageRole.human, "Commit despite Stop"),
        (ChatMessageRole.ai, "Answer 1: Commit despite Stop"),
    ]
    terminal = await client.get(
        f"/api/v1/chat/threads/{thread['id']}/streams/{stream_id}"
    )
    assert terminal.status_code == 204


async def test_stop_after_canonical_commit_waits_for_terminal_append(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread = await _new_thread(client, "Post-commit Stop race")
    first_delta = "Incomplete answer prefix — "
    final_delta = "now completed by the second delta."
    expected_answer = first_delta + final_delta
    assert expected_answer != first_delta
    _install_test_pdf_chat_agent(
        app,
        model=_StreamingChatModel([first_delta, final_delta]),
    )
    manager = app.state.retained_chat_run_manager
    thread_id = UUID(thread["id"])
    human_id = uuid4()
    prompt = "Block terminal append after commit"
    commit_observed = asyncio.Event()
    append_blocked = asyncio.Event()
    stop_started = asyncio.Event()
    release_append = asyncio.Event()
    blocked_chunk: bytes | None = None
    original_append = manager._append
    original_log = retained_module._log_retained_lifecycle

    async def gated_append(run: Any, chunk: bytes) -> None:
        nonlocal blocked_chunk
        if (
            run.thread_id == thread_id
            and run.execution.durable_commit_won
            and not append_blocked.is_set()
        ):
            commit_observed.set()
            blocked_chunk = chunk
            append_blocked.set()
            await release_append.wait()
        await original_append(run, chunk)

    def observed_log(**fields: Any) -> None:
        if fields["event"] == "stop_requested" and fields.get("thread_id") == thread_id:
            stop_started.set()
        original_log(**fields)

    monkeypatch.setattr(manager, "_append", gated_append)
    monkeypatch.setattr(retained_module, "_log_retained_lifecycle", observed_log)
    response = await _direct_stream_response(
        app,
        _submit_body(thread["id"], prompt, message_id=human_id),
    )
    stream_id = UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    stop_task: asyncio.Task[Any] | None = None
    try:
        await asyncio.wait_for(commit_observed.wait(), timeout=1)
        await asyncio.wait_for(append_blocked.wait(), timeout=1)
        run = manager._runs_by_stream[stream_id]
        assert run.execution.durable_commit_won
        assert blocked_chunk is not None
        buffered_body = b"".join(run.chunks).decode()
        buffered_chunks = _ui_chunks(buffered_body)
        assert _chunk_types(buffered_body) == [
            "start",
            "text-start",
            "text-delta",
            "text-delta",
            "text-end",
        ]
        assert isinstance(buffered_chunks[0], dict)
        assistant_id = buffered_chunks[0]["messageId"]
        UUID(assistant_id)
        assert buffered_chunks[0] == {
            "type": "start",
            "messageId": assistant_id,
            "messageMetadata": {"backend_message_id": assistant_id},
        }
        assert isinstance(buffered_chunks[1], dict)
        text_id = buffered_chunks[1]["id"]
        assert buffered_chunks[1] == {"type": "text-start", "id": text_id}
        assert buffered_chunks[2] == {
            "type": "text-delta",
            "id": text_id,
            "delta": first_delta,
        }
        assert buffered_chunks[3] == {
            "type": "text-delta",
            "id": text_id,
            "delta": final_delta,
        }
        assert buffered_chunks[4] == {"type": "text-end", "id": text_id}
        expected_metadata = {
            "type": "message-metadata",
            "messageMetadata": {"backend_message_id": assistant_id},
        }
        assert _ui_chunks(blocked_chunk.decode()) == [expected_metadata]

        stop_url = f"/api/v1/chat/threads/{thread['id']}/streams/{stream_id}"
        stop_task = asyncio.create_task(
            client.delete(
                stop_url,
                headers={"X-Request-ID": "req-stop-after-commit-before-append"},
            )
        )
        await asyncio.wait_for(stop_started.wait(), timeout=1)
        assert not stop_task.done()
        assert run.task is not None
        assert run.task.cancelling() == 0

        before_settlement = await _messages(client, thread["id"])
        expected_messages = [
            (str(human_id), ChatMessageRole.human, prompt),
            (assistant_id, ChatMessageRole.ai, expected_answer),
        ]
        assert [
            (message["id"], message["role"], message["content"])
            for message in before_settlement
        ] == expected_messages
        assert before_settlement[1]["content"] != first_delta

        release_append.set()
        stopped = await asyncio.wait_for(stop_task, timeout=1)
        assert stopped.status_code == 204
        assert run.delivery_outcome is RetainedChatRunOutcome.COMPLETED

        retained_body = b"".join(
            [chunk async for chunk in response.body_iterator]
        ).decode()
        retained_chunks = _ui_chunks(retained_body)
        assert _chunk_types(retained_body) == [
            "start",
            "text-start",
            "text-delta",
            "text-delta",
            "text-end",
            "message-metadata",
            "finish",
            "[DONE]",
        ]
        assert retained_chunks[:5] == buffered_chunks
        assert retained_chunks[-3:] == [
            expected_metadata,
            {"type": "finish", "finishReason": "stop"},
            "[DONE]",
        ]

        after_settlement = await _messages(client, thread["id"])
        assert [
            (message["id"], message["role"], message["content"])
            for message in after_settlement
        ] == expected_messages
        repeated = await client.delete(
            stop_url,
            headers={"X-Request-ID": "req-stop-after-commit-repeat"},
        )
        assert repeated.status_code == 204
        terminal = await client.get(stop_url)
        assert terminal.status_code == 204
        assert terminal.content == b""
    finally:
        release_append.set()
        if stop_task is not None and not stop_task.done():
            done, _pending = await asyncio.wait((stop_task,), timeout=1)
            if stop_task not in done:
                await _cancel_unsettled_task(stop_task)
        if stop_task is not None and stop_task.done() and not stop_task.cancelled():
            stop_task.exception()
        await response.body_iterator.aclose()


async def test_asgi_24_send_disconnect_detaches_reader_and_producer_completes(
    client,
    app,
) -> None:
    thread = await _new_thread(client, "Send disconnect")
    model = _GatedStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    response = await _direct_stream_response(
        app,
        _submit_body(thread["id"], "Disconnect me"),
    )
    body_chunks = 0

    async def disconnect_after_first_body(message) -> None:
        nonlocal body_chunks
        if message["type"] != "http.response.body":
            return
        body_chunks += 1
        if body_chunks > 1:
            raise OSError("client disconnected")

    with pytest.raises(ClientDisconnect):
        await response(
            {"type": "http", "asgi": {"spec_version": "2.4"}},
            _never_receive,
            disconnect_after_first_body,
        )

    assert body_chunks == 2
    assert not model.closed[("Disconnect me", 1)].is_set()

    stream_id = UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    replay = await app.state.retained_chat_run_manager.resume(
        thread_id=UUID(thread["id"]),
        stream_id=stream_id,
    )
    assert replay is not None
    model.release["Disconnect me"].set()
    replay_bytes = b"".join([chunk async for chunk in replay])
    assert replay_bytes.endswith(encode_ui_done().encode())
    assert [message["role"] for message in await _messages(client, thread["id"])] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
    ]


async def test_asgi_23_receive_disconnect_detaches_reader_and_resume_completes(
    client,
    app,
) -> None:
    thread = await _new_thread(client, "Receive disconnect")
    model = _GatedStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    response = await _direct_stream_response(
        app,
        _submit_body(thread["id"], "Disconnect me"),
    )

    async def disconnect_after_provider_starts():
        await model.started[("Disconnect me", 1)].wait()
        return {"type": "http.disconnect"}

    await response(
        {"type": "http", "asgi": {"spec_version": "2.3"}},
        disconnect_after_provider_starts,
        _discard_send,
    )

    assert not model.closed[("Disconnect me", 1)].is_set()
    stream_id = UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    replay = await app.state.retained_chat_run_manager.resume(
        thread_id=UUID(thread["id"]),
        stream_id=stream_id,
    )
    assert replay is not None
    model.release["Disconnect me"].set()
    assert b"".join([chunk async for chunk in replay]).endswith(
        encode_ui_done().encode()
    )
    assert [message["role"] for message in await _messages(client, thread["id"])] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
    ]


async def test_response_abort_does_not_stop_either_concurrent_thread(
    client,
    app,
) -> None:
    first = await _new_thread(client, "Concurrent A")
    second = await _new_thread(client, "Concurrent B")
    agent = _ControlledGateAgent()
    app.state.pdf_chat_agent = agent
    first_response = await _direct_stream_response(
        app,
        _submit_body(first["id"], "A"),
    )
    second_response = await _direct_stream_response(
        app,
        _submit_body(second["id"], "B"),
    )

    first_task = _serve_direct_response(first_response)
    second_task = _serve_direct_response(second_response)
    try:
        await asyncio.wait_for(agent.started[first["id"]].wait(), timeout=1)
        await asyncio.wait_for(agent.started[second["id"]].wait(), timeout=1)

        first_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_task
        assert not agent.closed[first["id"]].is_set()
        assert not agent.closed[second["id"]].is_set()
        assert not second_task.done()
    finally:
        await _cancel_unsettled_task(first_task)
        await _cancel_unsettled_task(second_task)

    first_stream_id = UUID(first_response.headers[RESUMABLE_STREAM_ID_HEADER])
    second_stream_id = UUID(second_response.headers[RESUMABLE_STREAM_ID_HEADER])
    assert (
        await app.state.retained_chat_run_manager.cancel(
            thread_id=UUID(first["id"]),
            stream_id=first_stream_id,
        )
        is RetainedChatRunOutcome.CANCELLED
    )
    assert not agent.closed[second["id"]].is_set()
    assert (
        await app.state.retained_chat_run_manager.cancel(
            thread_id=UUID(second["id"]),
            stream_id=second_stream_id,
        )
        is RetainedChatRunOutcome.CANCELLED
    )

    assert [message["role"] for message in await _messages(client, first["id"])] == [
        ChatMessageRole.human
    ]
    assert [message["role"] for message in await _messages(client, second["id"])] == [
        ChatMessageRole.human
    ]


async def test_response_cancellation_keeps_same_thread_reserved_until_stop(
    client,
    app,
) -> None:
    thread = await _new_thread(client, "Cancellation releases ownership")
    agent = _ControlledGateAgent()
    app.state.pdf_chat_agent = agent
    first_response = await _direct_stream_response(
        app,
        _submit_body(thread["id"], "Cancel me"),
    )
    first_task = _serve_direct_response(first_response)
    await asyncio.wait_for(agent.started[thread["id"]].wait(), timeout=1)
    first_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first_task
    assert not agent.closed[thread["id"]].is_set()

    unanswered = await _messages(client, thread["id"])

    retry_payload = {
        "id": thread["id"],
        "trigger": "regenerate-message",
        "messageId": unanswered[-1]["id"],
    }
    with pytest.raises(ChatRunActiveError):
        await _direct_stream_response(app, retry_payload)

    await app.state.retained_chat_run_manager.cancel(
        thread_id=UUID(thread["id"]),
        stream_id=UUID(first_response.headers[RESUMABLE_STREAM_ID_HEADER]),
    )
    retry_response = await _direct_stream_response(app, retry_payload)
    retry_task = _serve_direct_response(retry_response)
    try:
        await asyncio.wait_for(
            agent.call_started[(thread["id"], 2)].wait(),
            timeout=1,
        )
    finally:
        await _cancel_unsettled_task(retry_task)
        await app.state.retained_chat_run_manager.cancel(
            thread_id=UUID(thread["id"]),
            stream_id=UUID(retry_response.headers[RESUMABLE_STREAM_ID_HEADER]),
        )
