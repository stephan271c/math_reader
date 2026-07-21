from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.requests import ClientDisconnect

from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository
from app.chat.routes import (
    _project_edit_stream_command,
    _project_submit_stream_command,
    stream_chat_response,
)
from app.chat.runs.commands import EditSelectionRequestKind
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
from app.chat.streaming.response import OwnedStreamingResponse
from tests.app.chat_streaming_helpers import (
    _CountingStreamingChatModel,
    _FailingAgent,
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


async def test_request_bound_submit_returns_raw_ai_sdk_stream_and_persists(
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
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-vercel-ai-ui-message-stream"] == "v1"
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
            "selections": [selection],
            "project_document_events": [{"internal": True}],
        }
        assistant.metadata_json = {
            **assistant.metadata_json,
            "ui_parts": [
                {"type": "step-start"},
                {
                    "type": "data-private-run",
                    "data": {
                        "checkpoint_id": "nested-checkpoint",
                        "turn_id": "nested-turn",
                        "producer_assistant_run_id": "nested-producer",
                    },
                },
                {
                    "type": "tool-private-provider",
                    "toolCallId": "private-tool",
                    "state": "output-available",
                    "input": {"prompt": "private prompt", "provider": "secret"},
                    "output": {"stack": "private stack"},
                    "title": "Private tool",
                },
                {
                    "type": "tool-list_project_documents",
                    "toolCallId": "malformed-known-tool",
                    "state": "output-available",
                    "input": {"prompt": "nested private prompt"},
                    "output": [],
                    "title": "Listing documents",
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
        "ui_parts": [{"type": "step-start"}],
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


async def test_post_header_failure_emits_error_then_done_and_retry_uses_sql(
    client,
    app,
) -> None:
    thread = await _new_thread(client, "Direct retry")
    original_agent = app.state.pdf_chat_agent
    app.state.pdf_chat_agent = _FailingAgent()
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
    assert (
        _project_edit_stream_command(omitted).selection_request.kind
        is EditSelectionRequestKind.OMITTED
    )
    assert (
        _project_edit_stream_command(explicit_empty).selection_request.kind
        is EditSelectionRequestKind.EXPLICIT_EMPTY
    )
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
    assert (
        edit_command.selection_request.kind
        is EditSelectionRequestKind.EXPLICIT_NONEMPTY
    )
    assert edit_command.selections == tuple(edit.selections)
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


def test_cross_language_ui_stream_fixtures_are_python_serializer_output() -> None:
    success = _contract_stream_bytes(_success_contract_chunks())
    error = _contract_stream_bytes(
        [
            StartChunk(messageId="assistant-failed"),
            ErrorChunk(errorText="The assistant response failed."),
        ]
    )

    assert (_CONTRACT_FIXTURES / "success.sse").read_bytes() == success
    assert (_CONTRACT_FIXTURES / "error.sse").read_bytes() == error


class _RequestBoundGateAgent:
    def __init__(self) -> None:
        self.started: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.closed: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.calls: defaultdict[str, int] = defaultdict(int)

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
        self.started[thread_id].set()
        try:
            await asyncio.Event().wait()
        finally:
            self.closed[thread_id].set()
        if False:
            yield {}


class _YieldThenGateAgent(_RequestBoundGateAgent):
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
        self.started[thread_id].set()
        try:
            yield _message_stream_part("partial")
            await asyncio.Event().wait()
        finally:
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
    return await stream_chat_response(
        thread_id=UUID(str(body["id"])),
        payload=ChatStreamRequest.model_validate(body),
        request=request,
    )


async def _never_receive():
    await asyncio.Event().wait()


async def _discard_send(_message) -> None:
    return None


def _serve_direct_response(response) -> asyncio.Task[None]:
    scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
    return asyncio.create_task(response(scope, _never_receive, _discard_send))


async def test_owned_response_closes_completed_body_exactly_once() -> None:
    body = _CountingResponseBody(chunks=(b"complete",))
    response = OwnedStreamingResponse(body)

    await response(
        {"type": "http", "asgi": {"spec_version": "2.4"}},
        _never_receive,
        _discard_send,
    )

    assert body.close_calls == 1


async def test_owned_response_preserves_send_disconnect_when_cleanup_fails() -> None:
    body = _CountingResponseBody(
        chunks=(b"started",),
        close_error=RuntimeError("cleanup failed"),
    )
    response = OwnedStreamingResponse(body)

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


async def test_owned_response_preserves_producer_failure_when_cleanup_fails() -> None:
    producer_error = RuntimeError("producer failed")
    body = _CountingResponseBody(
        iteration_error=producer_error,
        close_error=RuntimeError("cleanup failed"),
    )
    response = OwnedStreamingResponse(body)

    with pytest.raises(RuntimeError, match="producer failed") as raised:
        await response(
            {"type": "http", "asgi": {"spec_version": "2.4"}},
            _never_receive,
            _discard_send,
        )

    assert raised.value is producer_error
    assert body.close_calls == 1


async def test_asgi_24_send_disconnect_closes_provider_without_partial_promotion(
    client,
    app,
) -> None:
    thread = await _new_thread(client, "Send disconnect")
    agent = _YieldThenGateAgent()
    app.state.pdf_chat_agent = agent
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

    await asyncio.wait_for(agent.closed[thread["id"]].wait(), timeout=1)
    assert body_chunks == 2
    assert [message["role"] for message in await _messages(client, thread["id"])] == [
        ChatMessageRole.human
    ]


async def test_asgi_23_receive_disconnect_closes_provider_without_partial_promotion(
    client,
    app,
) -> None:
    thread = await _new_thread(client, "Receive disconnect")
    agent = _RequestBoundGateAgent()
    app.state.pdf_chat_agent = agent
    response = await _direct_stream_response(
        app,
        _submit_body(thread["id"], "Disconnect me"),
    )

    async def disconnect_after_provider_starts():
        await agent.started[thread["id"]].wait()
        return {"type": "http.disconnect"}

    await response(
        {"type": "http", "asgi": {"spec_version": "2.3"}},
        disconnect_after_provider_starts,
        _discard_send,
    )

    await asyncio.wait_for(agent.closed[thread["id"]].wait(), timeout=1)
    assert [message["role"] for message in await _messages(client, thread["id"])] == [
        ChatMessageRole.human
    ]


async def test_request_abort_is_scoped_to_its_own_concurrent_thread(
    client,
    app,
) -> None:
    first = await _new_thread(client, "Concurrent A")
    second = await _new_thread(client, "Concurrent B")
    agent = _RequestBoundGateAgent()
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
        await asyncio.wait_for(agent.closed[first["id"]].wait(), timeout=1)
        assert not agent.closed[second["id"]].is_set()
        assert not second_task.done()
    finally:
        await _cancel_unsettled_task(first_task)
        await _cancel_unsettled_task(second_task)

    assert [message["role"] for message in await _messages(client, first["id"])] == [
        ChatMessageRole.human
    ]
    assert [message["role"] for message in await _messages(client, second["id"])] == [
        ChatMessageRole.human
    ]


async def test_request_cancellation_allows_later_same_thread_retry(
    client,
    app,
) -> None:
    thread = await _new_thread(client, "Cancellation releases ownership")
    agent = _RequestBoundGateAgent()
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
    await asyncio.wait_for(agent.closed[thread["id"]].wait(), timeout=1)

    unanswered = await _messages(client, thread["id"])

    retry_response = await _direct_stream_response(
        app,
        {
            "id": thread["id"],
            "trigger": "regenerate-message",
            "messageId": unanswered[-1]["id"],
        },
    )
    retry_task = _serve_direct_response(retry_response)
    try:
        async with asyncio.timeout(1):
            while agent.calls[thread["id"]] < 2:
                await asyncio.sleep(0)
    finally:
        await _cancel_unsettled_task(retry_task)
