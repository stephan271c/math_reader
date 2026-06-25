from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.streaming.langchain_adapter import AGENT_RUNTIME_STEP_METADATA_KEY
from app.chat.streaming.tool_parts import ChatStreamArtifactContractError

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


@pytest.mark.parametrize(
    (
        "tool_name",
        "tool_args",
        "tool_call_id",
        "tool_content",
        "artifact",
        "forbidden_data_part_type",
    ),
    (
        (
            "statement_search",
            {"query": "Lemma 4.4"},
            "call-statement",
            '{"name":"Lemma 4.4","references":[],"used_by":[]}',
            {
                "toolCallId": "other-call",
                "document_id": "doc-1",
                "document_title": "Doc One",
                "statement_index": 4,
                "name": "Lemma 4.4",
                "targets": [],
            },
            "data-statement-search-source",
        ),
        (
            "retrieve_project_context",
            {"query": "compactness"},
            "call-rag",
            '[{"chunk_id":"chunk_001","statements":[]}]',
            {"toolCallId": "other-call", "sources": []},
            "data-rag-sources",
        ),
    ),
)
async def test_mismatched_source_artifact_does_not_persist_assistant_metadata(
    client,
    app,
    tool_name: str,
    tool_args: dict,
    tool_call_id: str,
    tool_content: str,
    artifact: dict,
    forbidden_data_part_type: str,
) -> None:
    class MismatchedArtifactAgent:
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
                                        "name": tool_name,
                                        "args": tool_args,
                                        "id": tool_call_id,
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
                                content=tool_content,
                                name=tool_name,
                                tool_call_id=tool_call_id,
                                artifact=artifact,
                            )
                        ]
                    }
                },
            }

    app.state.pdf_chat_agent = MismatchedArtifactAgent()
    project = (
        await client.post("/api/v1/projects", json={"name": "Artifact mismatch"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    with pytest.raises(ChatStreamArtifactContractError, match="does not match"):
        await client.post(
            f"/api/v1/chat/threads/{thread['id']}/runs/stream",
            json={"message": "Use a tool with a mismatched artifact"},
        )

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human"]
    for message in messages:
        metadata = message.get("metadata_json") or {}
        assert not any(
            part.get("type") == forbidden_data_part_type
            for part in metadata.get("ui_parts", [])
        )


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
