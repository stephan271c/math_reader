from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from pydantic import TypeAdapter
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.requests import ClientDisconnect

from app.chat.agent.runtime_config import (
    PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
    pdf_chat_agent_config,
    pdf_chat_turn_input_config,
)
from app.chat.context.assistant_metadata import AssistantUiPart
from app.chat.message_parts import assistant_message_parts, message_parts_to_storage
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatStreamCursorInvalidError
from app.chat.routes import (
    RESUMABLE_STREAM_ID_HEADER,
    resume_chat_response_stream,
)
from app.chat.runs.retained import (
    RetainedChatRunLimits,
    RetainedChatRunManager,
)
from app.chat.streaming.protocol import (
    ErrorChunk,
    ReasoningProviderMetadata,
    ReasoningTimingMetadata,
    StartChunk,
    TextDeltaChunk,
    TextEndChunk,
    TextStartChunk,
    encode_ui_done,
    encode_ui_sse_chunk,
)
from app.chat.streaming.response import (
    ReaderStreamingResponse,
)
from app.external_sources.models import ExternalSourcePreferenceSource
from app.external_sources.errors import ExternalSourceNotFoundError
from app.settings.external_sources import ExternalSourceSettingsService
from tests.app.chat_agent_helpers import ScriptedToolChatModel
from tests.app.chat_message_test_support import list_persisted_chat_messages
from tests.app.chat_streaming_helpers import (
    _CountingStreamingChatModel,
    _FailingAgent,
    _GatedStreamingChatModel,
    _ReasoningStreamingChatModel,
    _chat_stream_timing_events,
    _chunk_types,
    _direct_request,
    _direct_stream_response,
    _discard_send,
    _edit_body,
    _install_test_pdf_chat_agent,
    _messages,
    _new_thread,
    _never_receive,
    _regenerate_body,
    _submit_body,
    _ui_chunks,
)


_CONTRACT_FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "chat_ui_stream"


async def test_retained_submit_returns_raw_ai_sdk_stream_and_persists(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    thread = await _new_thread(client, "Request stream")
    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body("Direct"),
        headers={"Origin": "http://localhost:3000"},
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-vercel-ai-ui-message-stream"] == "v1"
    assert {
        header.strip()
        for header in response.headers["access-control-expose-headers"].split(",")
    } == {RESUMABLE_STREAM_ID_HEADER, "ETag"}
    UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    assert _chunk_types(response.text) == [
        "start",
        "text-start",
        "text-delta",
        "text-end",
        "finish",
        "[DONE]",
    ]
    chunks = _ui_chunks(response.text)
    assert chunks[-2] == {"type": "finish", "finishReason": "stop"}
    messages = await _messages(client, thread["id"])
    assert [message["role"] for message in messages] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
    ]
    assert messages[0]["parts"] == [
        {
            "id": f"part-{messages[0]['id']}-0",
            "type": "text",
            "text": "Direct",
            "state": "done",
        }
    ]
    assert messages[1]["parts"] == [
        {
            "id": f"part-{messages[1]['id']}-0",
            "type": "text",
            "text": "Answer 1: Direct",
            "state": "done",
        }
    ]
    human_id = UUID(messages[0]["id"])

    thread_id = UUID(thread["id"])
    async with session_factory() as session:
        persisted = await list_persisted_chat_messages(session, thread_id)
        human, assistant = persisted
        assert assistant.metadata_json is not None
        checkpoint_id = assistant.metadata_json["checkpoint_id"]
        validated = await app.state.pdf_chat_checkpoint_history.resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=assistant,
        )
        assert validated.checkpoint_id == checkpoint_id
        assert str(validated.producer_assistant_run_id) == messages[1]["id"]

        selection = {
            "document_id": str(uuid4()),
            "document_title": "Historical notes",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
            "selected_text": "Persisted selection",
        }
        human.metadata_json = {"selections": [selection]}
        metadata = {
            **assistant.metadata_json,
            "ui_parts": [
                {
                    "type": "tool-list_project_documents",
                    "toolCallId": "list-private",
                    "state": "output-available",
                    "input": {"summary": "All project documents"},
                    "title": "Listing documents",
                },
                {
                    "type": "data-rag-sources",
                    "id": "retrieve-private",
                    "data": {
                        "sources": [
                            {
                                "sourceRef": "private-chunk",
                                "documentId": "private-document",
                                "chunkId": "private-chunk",
                                "rank": 1,
                                "score": 0.9,
                                "markdownLocation": {
                                    "start_line": None,
                                    "end_line": None,
                                    "start_offset": None,
                                    "end_offset": None,
                                },
                                "citationId": "private-document:chunk:private-chunk",
                                "title": "Private document",
                                "target": None,
                                "snippet": None,
                            }
                        ],
                    },
                },
            ],
            "citation_context": {"current_pdf_document_id": None},
        }
        assistant.parts_json = message_parts_to_storage(
            assistant_message_parts(
                message_id=assistant.id,
                ui_parts=TypeAdapter(tuple[AssistantUiPart, ...]).validate_python(
                    metadata.pop("ui_parts")
                ),
            )
        )
        assistant.metadata_json = metadata
        await session.commit()

    public_messages = await _messages(client, thread["id"])
    assert [message["id"] for message in public_messages] == [
        str(human_id),
        messages[1]["id"],
    ]
    assert public_messages[0]["selections"] == [
        {
            "document_id": selection["document_id"],
            "document_title": "Historical notes",
            "pages": selection["pages"],
            "text": selection["selected_text"],
            "selected_text": selection["selected_text"],
            "comment": None,
        }
    ]
    assert public_messages[1]["parts"] == [
        {
            "id": f"part-{messages[1]['id']}-0",
            "type": "tool-list_project_documents",
            "toolCallId": "list-private",
            "state": "output-available",
            "input": {"summary": "All project documents"},
            "title": "Listing documents",
        },
        {
            "type": "data-rag-sources",
            "id": f"part-{messages[1]['id']}-1",
            "data": {
                "sources": [
                    {
                        "sourceRef": "private-chunk",
                        "documentId": "private-document",
                        "chunkId": "private-chunk",
                        "citationId": "private-document:chunk:private-chunk",
                        "title": "Private document",
                        "regions": [],
                        "companions": [],
                        "snippet": None,
                    }
                ],
            },
        },
    ]
    assert public_messages[1]["citation_context"] == {"current_pdf_document_id": None}
    public_payload = repr(public_messages)
    for internal_field in (
        "checkpoint_id",
        "turn_id",
        "producer_assistant_run_id",
        "prepared_run",
        "project_document_events",
        "nested-checkpoint",
        "nested-turn",
        "nested-producer",
        "private prompt",
        "private stack",
        "private provider payload",
    ):
        assert internal_field not in public_payload


async def test_initial_submit_seeds_from_clean_root_despite_orphan_checkpoint(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    agent = _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    thread = await _new_thread(client, "Residue-safe initial submission")
    thread_id = UUID(thread["id"])
    orphan_human_id = uuid4()
    await agent.aseed_turn_input(
        {
            "messages": [
                HumanMessage(content="abandoned prompt", id=str(orphan_human_id))
            ]
        },
        pdf_chat_turn_input_config(
            str(thread_id),
            checkpoint_id=PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
            turn_id=str(uuid4()),
            human_message_id=str(orphan_human_id),
        ),
    )

    response = await client.post(
        f"/api/v1/chat/threads/{thread_id}/stream",
        json=_submit_body("fresh prompt"),
    )
    assert response.status_code == 200, response.text

    async with session_factory() as session:
        human, _assistant = await list_persisted_chat_messages(session, thread_id)
    assert human.input_checkpoint_id is not None
    state = await agent.aget_state(
        pdf_chat_agent_config(str(thread_id), checkpoint_id=human.input_checkpoint_id)
    )
    messages = state.values["messages"]
    assert [
        message.content for message in messages if isinstance(message, HumanMessage)
    ] == ["fresh prompt"]


async def test_retained_bad_external_read_file_recovers_and_stays_private(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private_reference = (
        "postgres://user:credential@private-host/db /tmp/private-corpus password=secret"
    )

    class ObservingRecoveryModel(ScriptedToolChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if self.i == 1:
                tool_errors = [
                    message
                    for message in messages
                    if isinstance(message, ToolMessage) and message.name == "read_file"
                ]
                assert len(tool_errors) == 1
                assert tool_errors[0].status == "error"
                assert "Source reference was not found" in str(tool_errors[0].content)
                assert private_reference not in str(tool_errors[0].content)
                assert "credential" not in str(tool_errors[0].content)
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )

    async with session_factory() as session:
        await ExternalSourceSettingsService(session).update(
            ExternalSourcePreferenceSource.NLAB,
            enabled=True,
        )

    async def failing_read(**_kwargs):
        raise ExternalSourceNotFoundError(private_reference)

    monkeypatch.setattr(
        "app.chat.agent.project_files.source_reader.external_source_read_impl",
        failing_read,
    )

    model = ObservingRecoveryModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {
                            "file_path": "/external/nlab/private.md",
                        },
                        "id": "call-private-external-source",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content=(
                    "That external source reference was unavailable, so I could not "
                    "use it."
                )
            ),
        ]
    )
    _install_test_pdf_chat_agent(app, model=model)
    thread = await _new_thread(client, "Recoverable external-source fetch")

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body("Use the supplied external-source reference"),
    )

    assert response.status_code == 200, response.text
    chunk_types = _chunk_types(response.text)
    assert "tool-output-error" in chunk_types
    assert "finish" in chunk_types
    assert chunk_types[-1] == "[DONE]"
    assert "error" not in chunk_types
    public_messages = await _messages(client, thread["id"])
    assert len(public_messages) == 2
    assistant = public_messages[1]
    tool_part = next(
        part for part in assistant["parts"] if part["type"] == "tool-read_file"
    )
    assert tool_part == {
        "id": f"part-{assistant['id']}-0",
        "type": "tool-read_file",
        "toolCallId": "call-private-external-source",
        "state": "output-error",
        "input": {
            "summary": "/external/nlab/private.md, starting at offset 0, up to 100 lines"
        },
        "title": "Reading file",
        "errorText": "Error: Source reference was not found. Copy file_path from source discovery.",
    }
    assert assistant["parts"][-1] == {
        "id": f"part-{assistant['id']}-1",
        "type": "text",
        "text": "That external source reference was unavailable, so I could not use it.",
        "state": "done",
    }

    thread_id = UUID(thread["id"])
    async with session_factory() as session:
        persisted = await list_persisted_chat_messages(session, thread_id)
        assert len(persisted) == 2
        _human, persisted_assistant = persisted
        assert persisted_assistant.metadata_json is not None
        checkpoint_id = persisted_assistant.metadata_json["checkpoint_id"]
        validated = await app.state.pdf_chat_checkpoint_history.resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=persisted_assistant,
        )
        assert validated.checkpoint_id == checkpoint_id
        assert validated.producer_assistant_run_id == persisted_assistant.id

    public_surfaces = (
        response.text + repr(public_messages) + repr(persisted_assistant.metadata_json)
    )
    assert private_reference not in public_surfaces
    for secret in ("credential", "/tmp", "password=secret", "private-corpus"):
        assert secret not in public_surfaces


async def test_missing_thread_checkpoint_does_not_block_unrelated_chat_mutations(
    client,
    app,
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    unsupported = await _new_thread(client, "Unsupported retained history")
    healthy = await _new_thread(client, "Healthy retained history")

    for thread, prompt in (
        (unsupported, "Unsupported first turn"),
        (healthy, "Healthy first turn"),
    ):
        response = await client.post(
            f"/api/v1/chat/threads/{thread['id']}/stream",
            json=_submit_body(prompt),
        )
        assert response.status_code == 200, response.text

    unsupported_before = await _messages(client, unsupported["id"])
    await app.state.pdf_chat_checkpoint_history.delete_thread(UUID(unsupported["id"]))

    empty = await _new_thread(client, "New empty history")
    empty_response = await client.post(
        f"/api/v1/chat/threads/{empty['id']}/stream",
        json=_submit_body("New thread remains available"),
    )
    healthy_response = await client.post(
        f"/api/v1/chat/threads/{healthy['id']}/stream",
        json=_submit_body("Healthy continuation remains available"),
    )

    assert empty_response.status_code == 200, empty_response.text
    assert healthy_response.status_code == 200, healthy_response.text
    assert len(await _messages(client, healthy["id"])) == 4

    unsupported_human, unsupported_assistant = unsupported_before
    rejected_responses = (
        await client.post(
            f"/api/v1/chat/threads/{unsupported['id']}/stream",
            json=_submit_body("Unavailable continuation"),
        ),
        await client.post(
            f"/api/v1/chat/threads/{unsupported['id']}/stream",
            json=_edit_body(unsupported_human["id"], "Unavailable edit"),
        ),
        await client.post(
            f"/api/v1/chat/threads/{unsupported['id']}/stream",
            json=_regenerate_body(unsupported_assistant["id"]),
        ),
    )

    for response in rejected_responses:
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "chat_checkpoint_unavailable"
    assert await _messages(client, unsupported["id"]) == unsupported_before


async def test_retained_reasoning_lifecycle_matches_canonical_history(
    client,
    app,
) -> None:
    _install_test_pdf_chat_agent(app, model=_ReasoningStreamingChatModel())
    thread = await _new_thread(client, "Reasoning stream")

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body("Trace this"),
        headers={"Origin": "http://localhost:3000"},
    )

    assert response.status_code == 200, response.text
    assert _chunk_types(response.text) == [
        "start",
        "reasoning-start",
        "reasoning-delta",
        "reasoning-end",
        "text-start",
        "text-delta",
        "text-end",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    chunks = [chunk for chunk in _ui_chunks(response.text) if isinstance(chunk, dict)]
    assert (
        next(chunk for chunk in chunks if chunk["type"] == "reasoning-delta")["delta"]
        == "Plan exactly."
    )
    terminal_metadata = next(
        chunk["messageMetadata"]
        for chunk in chunks
        if chunk["type"] == "message-metadata"
    )
    assert len(terminal_metadata["activity_segment_durations_ms"]) == 1

    messages = await _messages(client, thread["id"])
    reasoning_part, text_part = messages[-1]["parts"]
    assert reasoning_part == {
        "id": f"part-{messages[-1]['id']}-0",
        "type": "reasoning",
        "text": "Plan exactly.",
        "state": "done",
        "duration_ms": reasoning_part["duration_ms"],
    }
    assert isinstance(reasoning_part["duration_ms"], int)
    assert (
        messages[-1]["activity_segment_durations_ms"][0]
        >= reasoning_part["duration_ms"]
    )
    assert (
        messages[-1]["activity_segment_durations_ms"]
        == terminal_metadata["activity_segment_durations_ms"]
    )
    assert text_part == {
        "id": f"part-{messages[-1]['id']}-1",
        "type": "text",
        "text": "Answer with trace",
        "state": "done",
    }


@pytest.mark.parametrize("legacy_input", [False, True])
async def test_edit_uses_original_target_and_reload_sends_stable_assistant_id(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    legacy_input: bool,
) -> None:
    agent = _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    thread = await _new_thread(client, "Direct actions")
    initial = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body("Original"),
    )
    assert initial.status_code == 200
    initial_messages = await _messages(client, thread["id"])
    human_id = initial_messages[0]["id"]
    initial_assistant_id = initial_messages[-1]["id"]

    edited = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_edit_body(human_id, "Edited"),
    )
    assert edited.status_code == 200, edited.text
    edited_messages = await _messages(client, thread["id"])
    assert edited_messages[0]["id"] == human_id
    assert edited_messages[0]["parts"] == [
        {
            "id": f"part-{human_id}-0",
            "type": "text",
            "text": "Edited",
            "state": "done",
        }
    ]
    assert initial_assistant_id not in {message["id"] for message in edited_messages}
    edited_assistant_id = edited_messages[-1]["id"]

    thread_id = UUID(thread["id"])
    async with session_factory() as session:
        human, _ = await list_persisted_chat_messages(session, thread_id)
        input_checkpoint_id = human.input_checkpoint_id
        assert input_checkpoint_id is not None
        if legacy_input:
            human.input_checkpoint_id = None
            await session.commit()
    input_state = await agent.aget_state(
        pdf_chat_agent_config(str(thread_id), checkpoint_id=input_checkpoint_id)
    )

    for attempt in range(2):
        reloaded = await client.post(
            f"/api/v1/chat/threads/{thread_id}/stream",
            json=_regenerate_body(edited_assistant_id),
        )
        assert reloaded.status_code == 200, reloaded.text
        assert "error" not in _chunk_types(reloaded.text)
        reloaded_messages = await _messages(client, str(thread_id))
        assert [message["id"] for message in reloaded_messages[:-1]] == [human_id]
        assert reloaded_messages[-1]["id"] != edited_assistant_id
        edited_assistant_id = reloaded_messages[-1]["id"]
        async with session_factory() as session:
            human, assistant = await list_persisted_chat_messages(session, thread_id)
        if legacy_input and attempt == 0:
            # Successful compatibility replay establishes a native input pointer.
            assert human.input_checkpoint_id != input_checkpoint_id
            input_checkpoint_id = human.input_checkpoint_id
            assert input_checkpoint_id is not None
            input_state = await agent.aget_state(
                pdf_chat_agent_config(str(thread_id), checkpoint_id=input_checkpoint_id)
            )
        else:
            assert human.input_checkpoint_id == input_checkpoint_id
        assert (await agent.aget_state(input_state.config)).values == input_state.values
        final = await agent.aget_state(
            pdf_chat_agent_config(
                str(thread_id), checkpoint_id=assistant.metadata_json["checkpoint_id"]
            )
        )
        assert final.values["messages"][:-1] == input_state.values["messages"]
        assert final.values["messages"][-1].content == f"Answer {attempt + 3}: Edited"


@pytest.mark.parametrize("invalid_input", ["missing", "assistant_output"])
async def test_regeneration_rejects_invalid_saved_input_without_legacy_fallback(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    invalid_input: str,
) -> None:
    agent = _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    thread = await _new_thread(client, "Invalid regeneration input")
    initial = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body("Original"),
    )
    assert initial.status_code == 200, initial.text
    original = await _messages(client, thread["id"])
    thread_id = UUID(thread["id"])
    async with session_factory() as session:
        human, assistant = await list_persisted_chat_messages(session, thread_id)
        human.input_checkpoint_id = (
            str(uuid4())
            if invalid_input == "missing"
            else assistant.metadata_json["checkpoint_id"]
        )
        await session.commit()
    before = await agent.aget_state(pdf_chat_agent_config(str(thread_id)))

    rejected = await client.post(
        f"/api/v1/chat/threads/{thread_id}/stream",
        json=_regenerate_body(original[-1]["id"]),
    )

    assert rejected.status_code == 409, rejected.text
    assert rejected.json()["error"]["code"] == "chat_checkpoint_unavailable"
    assert await _messages(client, str(thread_id)) == original
    assert (await agent.aget_state(pdf_chat_agent_config(str(thread_id)))).config == (
        before.config
    )


@pytest.mark.parametrize("action", ["edit", "regenerate"])
async def test_failed_replacement_preserves_the_original_transcript(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    action: str,
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    thread = await _new_thread(client, "Failed edit")
    initial = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body("Original"),
    )
    assert initial.status_code == 200
    original_messages = await _messages(client, thread["id"])
    human_id = original_messages[0]["id"]
    async with session_factory() as session:
        human, _ = await list_persisted_chat_messages(session, UUID(thread["id"]))
        input_checkpoint_id = human.input_checkpoint_id

    original_agent = app.state.pdf_chat_agent
    app.state.pdf_chat_agent = _FailingAgent("private edit failure")
    try:
        failed = await client.post(
            f"/api/v1/chat/threads/{thread['id']}/stream",
            json=(
                _edit_body(human_id, "Edited")
                if action == "edit"
                else _regenerate_body(original_messages[-1]["id"])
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
    async with session_factory() as session:
        human, _ = await list_persisted_chat_messages(session, UUID(thread["id"]))
        assert human.input_checkpoint_id == input_checkpoint_id


async def test_post_header_failure_emits_error_then_done_without_leaking_diagnostics(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    thread = await _new_thread(client, "Direct retry")
    diagnostic_failure = "diagnostic sentinel api_key=private-observability-key"
    original_agent = app.state.pdf_chat_agent
    app.state.pdf_chat_agent = _FailingAgent(diagnostic_failure)
    try:
        failed = await client.post(
            f"/api/v1/chat/threads/{thread['id']}/stream",
            json=_submit_body("Retry me"),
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
    assert not hasattr(timing, "message")
    assert timing.error_type == "RuntimeError"
    assert not hasattr(timing, "error_message")
    assert diagnostic_failure not in repr(timing)
    failed_resume = await client.get(
        f"/api/v1/chat/threads/{thread['id']}/streams/"
        f"{failed.headers[RESUMABLE_STREAM_ID_HEADER]}",
        params={"cursor": 0},
    )
    assert failed_resume.status_code == 204
    assert failed_resume.content == b""
    assert [message["role"] for message in await _messages(client, thread["id"])] == [
        ChatMessageRole.human,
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
        UUID(thread["id"]),
        _submit_body(sensitive_content),
    )
    UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    body = b"".join([chunk async for chunk in response.body_iterator])

    assert body == failure_contract
    assert (
        await manager.cancel_active(
            thread_id=UUID(thread["id"]),
        )
        is None
    )
    assert [message["role"] for message in await _messages(client, thread["id"])] == [
        ChatMessageRole.human,
    ]
    timing_events = await _chat_stream_timing_events(
        session_factory,
        UUID(thread["id"]),
    )
    assert len(timing_events) == 1
    timing = timing_events[0]
    assert timing.correlation.request_id == f"req-{thread['id']}"
    assert timing.status == "failed"
    assert timing.error_type == "_RetainedBufferLimitError"
    assert not hasattr(timing, "error_message")
    assert sensitive_content not in repr(timing)


async def test_post_commit_retained_delivery_limit_preserves_canonical_assistant(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    caplog: pytest.LogCaptureFixture,
) -> None:
    thread = await _new_thread(client, "Post-commit retained delivery limit")
    thread_id = UUID(thread["id"])
    prompt = "private prompt sentinel"
    expected_answer = f"Answer 1: {prompt}"
    failure_contract = (
        encode_ui_sse_chunk(ErrorChunk(errorText="The assistant response failed."))
        + encode_ui_done()
    ).encode()
    representative_assistant_id = str(UUID(int=0))
    representative_text_id = f"part-{representative_assistant_id}-0"
    pre_commit_stream_bytes = sum(
        len(encode_ui_sse_chunk(chunk).encode())
        for chunk in (
            StartChunk(messageId=representative_assistant_id),
            TextStartChunk(
                id=representative_text_id,
                providerMetadata=ReasoningProviderMetadata(
                    mathReader=ReasoningTimingMetadata(partId=representative_text_id)
                ),
            ),
            TextDeltaChunk(id=representative_text_id, delta=expected_answer),
            TextEndChunk(id=representative_text_id),
        )
    )
    await app.state.retained_chat_run_manager.shutdown()
    manager = RetainedChatRunManager(
        app.state.chat_mutation_authority,
        limits=RetainedChatRunLimits(
            max_stream_bytes=pre_commit_stream_bytes + len(failure_contract)
        ),
    )
    app.state.retained_chat_run_manager = manager
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    app_logger = logging.getLogger("app")
    app_logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger="app.chat.runs.retained")
    response = await _direct_stream_response(
        app,
        thread_id,
        _submit_body(prompt),
    )
    stream_id = UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    try:
        retained_body = b"".join(
            [chunk async for chunk in response.body_iterator]
        ).decode()
        stopped = await client.delete(
            f"/api/v1/chat/threads/{thread['id']}/active-stream",
            headers={"X-Request-ID": "req-stop-after-commit-overflow"},
        )
        assert stopped.status_code == 204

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
        assert canonical_messages[0]["role"] == ChatMessageRole.human
        assert canonical_messages[0]["parts"] == [
            {
                "id": f"part-{canonical_messages[0]['id']}-0",
                "type": "text",
                "text": prompt,
                "state": "done",
            }
        ]
        assert canonical_messages[1]["role"] == ChatMessageRole.ai
        assert canonical_messages[1]["parts"] == [
            {
                "id": f"part-{canonical_messages[1]['id']}-0",
                "type": "text",
                "text": expected_answer,
                "state": "done",
            }
        ]
        assistant_id = UUID(canonical_messages[1]["id"])
        async with session_factory() as session:
            persisted = await list_persisted_chat_messages(session, thread_id)
            assert len(persisted) == 2
            human, assistant = persisted
            assert human.id == UUID(canonical_messages[0]["id"])
            assert assistant.id == assistant_id
            assert assistant.metadata_json is not None
            validated = (
                await app.state.pdf_chat_checkpoint_history.resolve_canonical_head(
                    thread_id=thread_id,
                    assistant_message=assistant,
                )
            )
            assert assistant.metadata_json["checkpoint_id"] == validated.checkpoint_id
            assert validated.producer_assistant_run_id == assistant_id
            assert validated.turn_id == assistant.turn_id

        timing_events = await _chat_stream_timing_events(session_factory, thread_id)
        assert len(timing_events) == 1
        timing = timing_events[0]
        assert timing.status == "failed"
        assert not hasattr(timing, "message")
        assert timing.error_type == "_RetainedBufferLimitError"
        assert not hasattr(timing, "error_message")

        terminal = await client.get(
            f"/api/v1/chat/threads/{thread['id']}/streams/{stream_id}",
            params={"cursor": 0},
        )
        assert terminal.status_code == 204
        assert terminal.content == b""
        refetched = await _messages(client, thread["id"])
        assert refetched == canonical_messages

        public_error_bytes = retained_body.encode()[-len(failure_contract) :]
        timing_repr = repr(timing)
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
        assert prompt.encode() not in public_error_bytes
        assert prompt not in timing_repr
        assert prompt not in retained_logs
    finally:
        app_logger.removeHandler(caplog.handler)
        await response.body_iterator.aclose()


async def test_stream_rejects_foreign_and_stale_explicit_reload_target(
    client,
    app,
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    thread = await _new_thread(client, "Direct targets")
    wrong_thread = await _new_thread(client, "Wrong target")

    foreign_submit = await client.post(
        f"/api/v1/chat/threads/{wrong_thread['id']}/stream",
        json=_submit_body("Foreign canonical turn"),
    )
    assert foreign_submit.status_code == 200
    foreign_messages = await _messages(client, wrong_thread["id"])

    submitted = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body("Canonical"),
    )
    assert submitted.status_code == 200
    canonical_messages = await _messages(client, thread["id"])

    foreign = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_regenerate_body(foreign_messages[-1]["id"]),
    )
    assert foreign.status_code == 409

    reloaded = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_regenerate_body(canonical_messages[-1]["id"]),
    )
    assert reloaded.status_code == 200
    replaced_messages = await _messages(client, thread["id"])
    assert replaced_messages[-1]["id"] != canonical_messages[-1]["id"]

    stale = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_regenerate_body(canonical_messages[-1]["id"]),
    )
    assert stale.status_code == 409
    assert await _messages(client, thread["id"]) == replaced_messages


@pytest.mark.parametrize(
    "command",
    [
        "submit",
        "edit",
        "regenerate",
    ],
)
async def test_stream_route_wires_extra_forbid_for_each_command_family(
    client,
    command: str,
) -> None:
    thread = await _new_thread(client, f"Strict {command}")
    if command == "submit":
        body = _submit_body("Strict submit", messageId=str(uuid4()))
    elif command == "edit":
        body = _edit_body(str(uuid4()), "Strict edit")
        body["selections"] = []
    else:
        body = _regenerate_body(str(uuid4()), workspaceState=None)

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=body,
    )

    assert response.status_code == 422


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


async def test_resume_route_continues_from_validated_byte_cursor(
    client,
    app,
) -> None:
    thread = await _new_thread(client, "Resume route")
    model = _GatedStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    original = await _direct_stream_response(
        app,
        UUID(thread["id"]),
        _submit_body("Resume me"),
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
    while len(original_sent) < 3:
        await asyncio.sleep(0)
    first_chunk = original_sent[0]
    first_boundary = len(first_chunk)
    retained_end = sum(map(len, original_sent))

    wrong_thread = await resume_chat_response_stream(
        thread_id=uuid4(),
        stream_id=stream_id,
        request=_direct_request(app),
        cursor=retained_end,
    )
    unknown = await resume_chat_response_stream(
        thread_id=UUID(thread["id"]),
        stream_id=uuid4(),
        request=_direct_request(app),
        cursor=retained_end,
    )
    assert wrong_thread.status_code == 204
    assert unknown.status_code == 204
    assert wrong_thread.body == b""
    assert unknown.body == b""

    from_zero = await resume_chat_response_stream(
        thread_id=UUID(thread["id"]),
        stream_id=stream_id,
        request=_direct_request(app, request_id="req-resume-zero"),
        cursor=0,
    )
    assert isinstance(from_zero, ReaderStreamingResponse)
    assert await anext(from_zero.body_iterator) == first_chunk
    await from_zero.body_iterator.aclose()

    negative = await client.get(
        f"/api/v1/chat/threads/{thread['id']}/streams/{stream_id}",
        params={"cursor": -1},
    )
    assert negative.status_code == 422
    with pytest.raises(ChatStreamCursorInvalidError) as past_end:
        await resume_chat_response_stream(
            thread_id=UUID(thread["id"]),
            stream_id=stream_id,
            request=_direct_request(app),
            cursor=retained_end + 1,
        )
    with pytest.raises(ChatStreamCursorInvalidError) as misaligned:
        await resume_chat_response_stream(
            thread_id=UUID(thread["id"]),
            stream_id=stream_id,
            request=_direct_request(app),
            cursor=first_boundary + 1,
        )
    assert past_end.value.details == misaligned.value.details == {}

    resumed_middle = await resume_chat_response_stream(
        thread_id=UUID(thread["id"]),
        stream_id=stream_id,
        request=_direct_request(app, request_id="req-resume-middle"),
        cursor=first_boundary,
    )
    resumed_end = await resume_chat_response_stream(
        thread_id=UUID(thread["id"]),
        stream_id=stream_id,
        request=_direct_request(app, request_id="req-resume-end"),
        cursor=retained_end,
    )
    assert isinstance(resumed_middle, ReaderStreamingResponse)
    assert isinstance(resumed_end, ReaderStreamingResponse)
    assert resumed_middle.headers["x-vercel-ai-ui-message-stream"] == "v1"

    async def collect(response: ReaderStreamingResponse) -> bytes:
        return b"".join([chunk async for chunk in response.body_iterator])

    middle_task = asyncio.create_task(collect(resumed_middle))
    end_task = asyncio.create_task(collect(resumed_end))
    model.release["Resume me"].set()
    middle_body, end_body = await asyncio.wait_for(
        asyncio.gather(middle_task, end_task),
        timeout=1,
    )
    await asyncio.wait_for(original_task, timeout=1)
    original_body = b"".join(original_sent)
    assert middle_body == original_body[first_boundary:]
    assert end_body == original_body[retained_end:]
    assert _chunk_types(original_body.decode()) == [
        "start",
        "text-start",
        "text-delta",
        "text-end",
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
        cursor=0,
    )
    assert settled.status_code == 204
    assert settled.body == b""
