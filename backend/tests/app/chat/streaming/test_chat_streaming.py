from __future__ import annotations

from collections.abc import AsyncIterator
from uuid import uuid4

from langchain_core.messages import AIMessageChunk, SystemMessage

from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.streaming.langchain_adapter import AGENT_RUNTIME_STEP_METADATA_KEY

from tests.app.chat_streaming_helpers import (
    assert_chunk_types,
    assert_empty_success_chunks,
    assert_stream_error_chunks,
    _create_chat_thread,
    _EmptyAgent,
    _FailingAgent,
    _install_test_pdf_chat_agent,
    _message_stream_part,
    _StreamingChatModel,
    _ui_chunks,
)


async def test_fastapi_chat_streams_and_persists_messages(client, app) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Chat"})).json()
    thread = await _create_chat_thread(client, project["id"])

    first = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Hello agent"},
    )
    assert first.status_code == 200
    assert first.headers["x-vercel-ai-ui-message-stream"] == "v1"
    assert_chunk_types(
        first.text,
        [
            "start",
            "text-start",
            "text-delta",
            "text-end",
            "message-metadata",
            "finish",
            "[DONE]",
        ],
    )
    assert "Echo: Hello agent" in first.text

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human", "ai"]
    assert messages[0]["content"] == "Hello agent"
    assert messages[1]["content"] == "Echo: Hello agent"

    second = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Second turn"},
    )
    assert second.status_code == 200
    assert "Echo: Second turn" in second.text

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Hello agent",
        "Echo: Hello agent",
        "Second turn",
        "Echo: Second turn",
    ]

    state = await app.state.pdf_chat_agent.aget_state(
        pdf_chat_agent_config(thread["id"])
    )
    checkpoint_contents = [
        message.content
        for message in state.values["messages"]
        if getattr(message, "type", None) in {"human", "ai"}
    ]
    assert checkpoint_contents[-4:] == [
        "Hello agent",
        "Echo: Hello agent",
        "Second turn",
        "Echo: Second turn",
    ]


async def test_active_selection_payload_reaches_agent_context(client, app) -> None:
    class CapturingAgent:
        context: dict | None = None

        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del config, stream_mode, version
            self.context = context
            del agent_input
            yield _message_stream_part(f"Selection: {context['selection']['text']}")

    agent = CapturingAgent()
    app.state.pdf_chat_agent = agent
    project = (await client.post("/api/v1/projects", json={"name": "Selection"})).json()
    thread = await _create_chat_thread(client, project["id"])
    selection = {
        "document_id": str(uuid4()),
        "text": "selected integral",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={
            "message": "Explain this",
            "selection": selection,
            "currentPdfName": "Active Paper.pdf",
            "currentPdfDocumentId": str(uuid4()),
        },
    )

    assert response.status_code == 200
    assert "Selection: selected integral" in response.text
    assert agent.context is not None
    assert agent.context["project_id"] == project["id"]
    assert agent.context["selection"] == selection
    assert agent.context["currentPdfName"] == "Active Paper.pdf"
    assert agent.context["currentPdfDocumentId"] is not None


async def test_stream_error_does_not_persist_assistant_message(client, app) -> None:
    app.state.pdf_chat_agent = _FailingAgent()
    project = (await client.post("/api/v1/projects", json={"name": "Errors"})).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "This should fail"},
    )

    assert response.status_code == 200
    assert_stream_error_chunks(response.text, error_text="bad llm configuration")

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human"]
    assert messages[0]["content"] == "This should fail"


async def test_system_message_stream_chunk_is_rejected_without_leaking_content(
    client,
    app,
) -> None:
    class SystemMessageAgent:
        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del agent_input, config, context, stream_mode, version
            yield {
                "type": "messages",
                "data": (
                    SystemMessage(content="private generated context"),
                    {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
                ),
            }

    app.state.pdf_chat_agent = SystemMessageAgent()
    project = (
        await client.post("/api/v1/projects", json={"name": "System privacy"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Do not leak context"},
    )

    assert response.status_code == 200
    assert_stream_error_chunks(
        response.text,
        error_text="Internal system messages cannot be streamed to the UI.",
    )
    assert "private generated context" not in response.text

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human"]


async def test_empty_successful_stream_persists_empty_assistant_marker(
    client, app
) -> None:
    app.state.pdf_chat_agent = _EmptyAgent()
    project = (
        await client.post("/api/v1/projects", json={"name": "Empty output"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Return nothing"},
    )

    assert response.status_code == 200
    assert_empty_success_chunks(response.text)
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human", "ai"]
    assert messages[-1]["content"] == ""
    assert messages[-1]["metadata_json"] == {"empty_response": True}


async def test_chat_streams_multiple_text_deltas(client, app) -> None:
    class ChunkedAgent:
        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del agent_input, config, context
            assert stream_mode == ["updates", "messages"]
            assert version == "v2"
            yield _message_stream_part("Hello ")
            yield _message_stream_part("stream")

    app.state.pdf_chat_agent = ChunkedAgent()
    project = (await client.post("/api/v1/projects", json={"name": "Deltas"})).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Stream this"},
    )

    assert response.status_code == 200
    assert_chunk_types(
        response.text,
        [
            "start",
            "text-start",
            "text-delta",
            "text-delta",
            "text-end",
            "message-metadata",
            "finish",
            "[DONE]",
        ],
    )
    chunks = _ui_chunks(response.text)
    start_chunk = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "start"
    )
    metadata_chunk = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "message-metadata"
    )
    assert "citation_context" not in start_chunk["messageMetadata"]
    assert "citation_context" not in metadata_chunk["messageMetadata"]
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["content"] == "Hello stream"
    assert messages[-1]["metadata_json"] is None


async def test_chat_stream_persists_citation_context_for_current_pdf(
    client, app
) -> None:
    class ChunkedAgent:
        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del agent_input, config, context, stream_mode, version
            yield _message_stream_part("Cited answer")

    app.state.pdf_chat_agent = ChunkedAgent()
    project = (
        await client.post("/api/v1/projects", json={"name": "Citation context"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={
            "message": "Stream this",
            "currentPdfDocumentId": "doc-active",
        },
    )

    assert response.status_code == 200
    chunks = _ui_chunks(response.text)
    start_chunk = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "start"
    )
    metadata_chunk = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "message-metadata"
    )
    assert start_chunk["messageMetadata"]["citation_context"] == {
        "current_pdf_document_id": "doc-active"
    }
    assert metadata_chunk["messageMetadata"]["citation_context"] == {
        "current_pdf_document_id": "doc-active"
    }
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["metadata_json"] == {
        "citation_context": {"current_pdf_document_id": "doc-active"}
    }


async def test_chat_streams_reasoning_without_persisting_reasoning_text(
    client, app
) -> None:
    class ReasoningAgent:
        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del agent_input, config, context, stream_mode, version
            yield {
                "type": "messages",
                "data": (
                    AIMessageChunk(
                        content=[
                            {"type": "reasoning", "text": "private thought"},
                            {"type": "text", "text": "Public answer"},
                        ]
                    ),
                    {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
                ),
            }

    app.state.pdf_chat_agent = ReasoningAgent()
    project = (await client.post("/api/v1/projects", json={"name": "Reasoning"})).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Think"},
    )

    assert response.status_code == 200
    assert_chunk_types(
        response.text,
        [
            "start",
            "reasoning-start",
            "reasoning-delta",
            "text-start",
            "text-delta",
            "reasoning-end",
            "text-end",
            "message-metadata",
            "finish",
            "[DONE]",
        ],
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["content"] == "Public answer"
    assert "private thought" not in messages[-1]["content"]


async def test_chat_streams_unknown_content_blocks_as_text(client, app) -> None:
    class UnknownBlockAgent:
        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del agent_input, config, context, stream_mode, version
            yield {
                "type": "messages",
                "data": (
                    AIMessageChunk(content=[{"type": "code", "text": "x = 1"}]),
                    {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
                ),
            }

    app.state.pdf_chat_agent = UnknownBlockAgent()
    project = (await client.post("/api/v1/projects", json={"name": "Blocks"})).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Show code"},
    )

    assert response.status_code == 200
    assert_chunk_types(
        response.text,
        [
            "start",
            "text-start",
            "text-delta",
            "text-end",
            "message-metadata",
            "finish",
            "[DONE]",
        ],
    )
    chunks = _ui_chunks(response.text)
    text_delta = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "text-delta"
    )
    assert text_delta["delta"] == "x = 1"
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["content"] == "x = 1"


async def test_langchain_chat_agent_streams_model_token_deltas(client, app) -> None:
    _install_test_pdf_chat_agent(
        app,
        model=_StreamingChatModel(["Hello ", "agent stream"]),
    )
    project = (await client.post("/api/v1/projects", json={"name": "Agent"})).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Stream through agent"},
    )

    assert response.status_code == 200
    assert_chunk_types(
        response.text,
        [
            "start",
            "text-start",
            "text-delta",
            "text-delta",
            "text-end",
            "message-metadata",
            "finish",
            "[DONE]",
        ],
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["content"] == "Hello agent stream"
