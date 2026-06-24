from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.streaming.langchain_adapter import AGENT_RUNTIME_STEP_METADATA_KEY

from tests.app.chat_streaming_helpers import (
    assert_chunk_types,
    _create_chat_thread,
    _message_stream_part,
    _ui_chunks,
)


async def test_stream_error_after_open_tool_step_propagates(client, app) -> None:
    class FailingAfterToolStartAgent:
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
                "type": "updates",
                "data": {
                    "agent": {
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "list_project_documents",
                                        "args": {},
                                        "id": "call-list",
                                        "type": "tool_call",
                                    }
                                ],
                            )
                        ]
                    }
                },
            }
            raise RuntimeError("tool step failed")

    app.state.pdf_chat_agent = FailingAfterToolStartAgent()
    project = (
        await client.post("/api/v1/projects", json={"name": "Step errors"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    with pytest.raises(RuntimeError, match="tool step failed"):
        await client.post(
            f"/api/v1/chat/threads/{thread['id']}/runs/stream",
            json={"message": "Start a tool then fail"},
        )

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human"]


async def test_chat_stream_closes_unfinished_tool_step_before_persistence(
    client,
    app,
) -> None:
    class UnfinishedToolAgent:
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
                "type": "updates",
                "data": {
                    "agent": {
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "list_project_documents",
                                        "args": {},
                                        "id": "call-list",
                                        "type": "tool_call",
                                    }
                                ],
                            )
                        ]
                    }
                },
            }

    app.state.pdf_chat_agent = UnfinishedToolAgent()
    project = (
        await client.post("/api/v1/projects", json={"name": "Unfinished tool"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Start a tool"},
    )

    assert response.status_code == 200
    assert_chunk_types(
        response.text,
        [
            "start",
            "start-step",
            "tool-input-available",
            "finish-step",
            "message-metadata",
            "finish",
            "[DONE]",
        ],
    )
    chunks = _ui_chunks(response.text)
    assert (
        sum(
            1
            for chunk in chunks
            if isinstance(chunk, dict) and chunk["type"] == "finish-step"
        )
        == 1
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    tool_part = messages[-1]["metadata_json"]["ui_parts"][1]
    assert tool_part == {
        "type": "tool-list_project_documents",
        "toolCallId": "call-list",
        "state": "input-available",
        "input": {},
        "title": "Listing documents",
    }


async def test_chat_restarts_reasoning_after_tool_step_finish(client, app) -> None:
    class ReasoningToolAgent:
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
                    AIMessageChunk(content=[{"type": "reasoning", "text": "plan"}]),
                    {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
                ),
            }
            yield {
                "type": "updates",
                "data": {
                    "agent": {
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "list_project_documents",
                                        "args": {},
                                        "id": "call-list",
                                        "type": "tool_call",
                                    }
                                ],
                            )
                        ]
                    }
                },
            }
            yield {
                "type": "updates",
                "data": {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content="[]",
                                name="list_project_documents",
                                tool_call_id="call-list",
                            )
                        ]
                    }
                },
            }
            yield {
                "type": "messages",
                "data": (
                    AIMessageChunk(
                        content=[
                            {"type": "reasoning", "text": "after tool"},
                            {"type": "text", "text": "Final answer"},
                        ]
                    ),
                    {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
                ),
            }

    app.state.pdf_chat_agent = ReasoningToolAgent()
    project = (
        await client.post("/api/v1/projects", json={"name": "Reasoning tools"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Think and use a tool"},
    )

    assert response.status_code == 200
    assert_chunk_types(
        response.text,
        [
            "start",
            "reasoning-start",
            "reasoning-delta",
            "start-step",
            "tool-input-available",
            "tool-output-available",
            "reasoning-end",
            "finish-step",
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

    chunks = _ui_chunks(response.text)
    reasoning_starts = [
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "reasoning-start"
    ]
    assert len(reasoning_starts) == 2
    assert reasoning_starts[1]["id"].endswith("-2")

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["content"] == "Final answer"
    assert "after tool" not in messages[-1]["content"]


async def test_chat_streams_tool_steps_before_final_answer(client, app) -> None:
    class ToolAgent:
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
                "type": "updates",
                "data": {
                    "agent": {
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "list_project_documents",
                                        "args": {},
                                        "id": "call-list",
                                        "type": "tool_call",
                                    }
                                ],
                            )
                        ]
                    }
                },
            }
            yield {
                "type": "updates",
                "data": {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content="[]",
                                name="list_project_documents",
                                tool_call_id="call-list",
                            )
                        ]
                    }
                },
            }
            yield _message_stream_part("Done.")

    app.state.pdf_chat_agent = ToolAgent()
    project = (await client.post("/api/v1/projects", json={"name": "Tools"})).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Use a tool"},
    )

    assert response.status_code == 200
    assert_chunk_types(
        response.text,
        [
            "start",
            "start-step",
            "tool-input-available",
            "tool-output-available",
            "finish-step",
            "text-start",
            "text-delta",
            "text-end",
            "message-metadata",
            "finish",
            "[DONE]",
        ],
    )
    chunks = _ui_chunks(response.text)
    tool_input = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "tool-input-available"
    )
    assert tool_input["toolName"] == "list_project_documents"
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["metadata_json"]["ui_parts"][1]["state"] == "output-available"


async def test_chat_streams_tool_error_and_persists_error_state(client, app) -> None:
    class ToolAgent:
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
                "type": "updates",
                "data": {
                    "agent": {
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "read_file",
                                        "args": {"document_id": "doc-missing"},
                                        "id": "call-read",
                                        "type": "tool_call",
                                    }
                                ],
                            )
                        ]
                    }
                },
            }
            yield {
                "type": "updates",
                "data": {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content="Document OCR unavailable",
                                name="read_file",
                                tool_call_id="call-read",
                                status="error",
                            )
                        ]
                    }
                },
            }
            yield _message_stream_part("Done.")

    app.state.pdf_chat_agent = ToolAgent()
    project = (
        await client.post("/api/v1/projects", json={"name": "Tool errors"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Use a broken tool"},
    )

    assert response.status_code == 200
    assert_chunk_types(
        response.text,
        [
            "start",
            "start-step",
            "tool-input-available",
            "tool-output-error",
            "finish-step",
            "text-start",
            "text-delta",
            "text-end",
            "message-metadata",
            "finish",
            "[DONE]",
        ],
    )
    chunks = _ui_chunks(response.text)
    tool_output = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "tool-output-error"
    )
    assert tool_output["errorText"] == "Document OCR unavailable"
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    tool_part = messages[-1]["metadata_json"]["ui_parts"][1]
    assert tool_part["state"] == "output-error"
    assert tool_part["errorText"] == "Document OCR unavailable"
    assert "output" not in tool_part
