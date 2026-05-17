from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from app.chat.graph.pdf_chat import create_pdf_chat_agent
from app.chat.streaming import _step_events_from_updates


def _ui_chunks(body: str) -> list[dict | str]:
    chunks: list[dict | str] = []
    for block in body.strip().split("\n\n"):
        data = ""
        for line in block.splitlines():
            if line.startswith("data: "):
                data = line.removeprefix("data: ")
        if data == "[DONE]":
            chunks.append("[DONE]")
        elif data:
            chunks.append(json.loads(data))
    return chunks


def _chunk_types(body: str) -> list[str]:
    return [
        chunk if isinstance(chunk, str) else chunk["type"] for chunk in _ui_chunks(body)
    ]


async def test_fastapi_chat_streams_and_persists_messages(client, app) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Chat"})).json()
    thread_response = await client.post(
        f"/api/v1/projects/{project['id']}/chat/threads",
        json={"document_ids": []},
    )
    assert thread_response.status_code == 201
    thread = thread_response.json()

    first = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Hello graph", "document_ids": []},
    )
    assert first.status_code == 200
    assert first.headers["x-vercel-ai-ui-message-stream"] == "v1"
    assert _chunk_types(first.text) == [
        "start",
        "text-start",
        "text-delta",
        "text-end",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    assert "Echo: Hello graph" in first.text

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human", "ai"]
    assert messages[0]["content"] == "Hello graph"
    assert messages[1]["content"] == "Echo: Hello graph"

    second = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Second turn", "document_ids": []},
    )
    assert second.status_code == 200
    assert "Echo: Second turn" in second.text

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Hello graph",
        "Echo: Hello graph",
        "Second turn",
        "Echo: Second turn",
    ]

    state = await app.state.pdf_chat_graph.aget_state(
        {"configurable": {"thread_id": thread["id"]}}
    )
    checkpoint_contents = [
        message.content
        for message in state.values["messages"]
        if getattr(message, "type", None) in {"human", "ai"}
    ]
    assert checkpoint_contents[-4:] == [
        "Hello graph",
        "Echo: Hello graph",
        "Second turn",
        "Echo: Second turn",
    ]


async def test_chat_rejects_documents_outside_project(client) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Scoped"})).json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"document_ids": []},
        )
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Use this document", "document_ids": [str(uuid4())]},
    )

    assert response.status_code == 400
    assert "not linked" in response.json()["detail"]


async def test_chat_threads_are_listed_by_project(client) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Threads"})).json()
    created = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"title": "A thread", "document_ids": []},
        )
    ).json()

    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()

    assert len(threads) == 1
    assert threads[0]["id"] == created["id"]
    assert threads[0]["preview"] == "A thread"


async def test_active_selection_payload_reaches_graph_context(client, app) -> None:
    class CapturingGraph:
        context: dict | None = None

        async def astream(
            self,
            graph_input: dict,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del config, stream_mode, version
            self.context = context
            del graph_input
            yield _message_stream_part(f"Selection: {context['selection']['text']}")

    graph = CapturingGraph()
    app.state.pdf_chat_graph = graph
    project = (await client.post("/api/v1/projects", json={"name": "Selection"})).json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"document_ids": []},
        )
    ).json()
    selection = {
        "document_id": str(uuid4()),
        "text": "selected integral",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={
            "message": "Explain this",
            "document_ids": [],
            "selection": selection,
            "currentPdfName": "Active Paper.pdf",
            "currentPdfDocumentId": str(uuid4()),
        },
    )

    assert response.status_code == 200
    assert "Selection: selected integral" in response.text
    assert graph.context is not None
    assert graph.context["project_id"] == project["id"]
    assert graph.context["selection"] == selection
    assert graph.context["currentPdfName"] == "Active Paper.pdf"
    assert graph.context["currentPdfDocumentId"] is not None


async def test_stream_error_does_not_persist_assistant_message(client, app) -> None:
    class FailingGraph:
        async def astream(
            self,
            graph_input: dict,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del graph_input, config, context, stream_mode, version
            raise RuntimeError("bad llm configuration")
            yield {}

    app.state.pdf_chat_graph = FailingGraph()
    project = (await client.post("/api/v1/projects", json={"name": "Errors"})).json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"document_ids": []},
        )
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "This should fail", "document_ids": []},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "error",
        "finish",
        "[DONE]",
    ]
    assert "bad llm configuration" in response.text

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human"]
    assert messages[0]["content"] == "This should fail"


async def test_stream_error_closes_open_tool_step(client, app) -> None:
    class FailingAfterToolStartGraph:
        async def astream(
            self,
            graph_input: dict,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del graph_input, config, context, stream_mode, version
            yield {
                "type": "updates",
                "data": {
                    "agent": {
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "list_scoped_documents",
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
            raise RuntimeError("tool node failed")

    app.state.pdf_chat_graph = FailingAfterToolStartGraph()
    project = (
        await client.post("/api/v1/projects", json={"name": "Step errors"})
    ).json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"document_ids": []},
        )
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Start a tool then fail", "document_ids": []},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "start-step",
        "tool-input-available",
        "finish-step",
        "error",
        "finish",
        "[DONE]",
    ]
    assert "tool node failed" in response.text

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human"]


async def test_chat_streams_multiple_text_deltas(client, app) -> None:
    class ChunkedGraph:
        async def astream(
            self,
            graph_input: dict,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del graph_input, config, context
            assert stream_mode == ["updates", "messages"]
            assert version == "v2"
            yield _message_stream_part("Hello ")
            yield _message_stream_part("stream")

    app.state.pdf_chat_graph = ChunkedGraph()
    project = (await client.post("/api/v1/projects", json={"name": "Deltas"})).json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"document_ids": []},
        )
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Stream this", "document_ids": []},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "text-start",
        "text-delta",
        "text-delta",
        "text-end",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["content"] == "Hello stream"


async def test_chat_streams_reasoning_without_persisting_reasoning_text(
    client, app
) -> None:
    class ReasoningGraph:
        async def astream(
            self,
            graph_input: dict,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del graph_input, config, context, stream_mode, version
            yield {
                "type": "messages",
                "data": (
                    AIMessageChunk(
                        content=[
                            {"type": "reasoning", "text": "private thought"},
                            {"type": "text", "text": "Public answer"},
                        ]
                    ),
                    {"langgraph_node": "agent"},
                ),
            }

    app.state.pdf_chat_graph = ReasoningGraph()
    project = (await client.post("/api/v1/projects", json={"name": "Reasoning"})).json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"document_ids": []},
        )
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Think", "document_ids": []},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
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
    ]
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["content"] == "Public answer"
    assert "private thought" not in messages[-1]["content"]


async def test_chat_streams_unknown_content_blocks_as_text(client, app) -> None:
    class UnknownBlockGraph:
        async def astream(
            self,
            graph_input: dict,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del graph_input, config, context, stream_mode, version
            yield {
                "type": "messages",
                "data": (
                    AIMessageChunk(content=[{"type": "code", "text": "x = 1"}]),
                    {"langgraph_node": "agent"},
                ),
            }

    app.state.pdf_chat_graph = UnknownBlockGraph()
    project = (await client.post("/api/v1/projects", json={"name": "Blocks"})).json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"document_ids": []},
        )
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Show code", "document_ids": []},
    )

    assert response.status_code == 200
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


async def test_chat_streams_tool_steps_before_final_answer(client, app) -> None:
    class ToolGraph:
        async def astream(
            self,
            graph_input: dict,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del graph_input, config, context, stream_mode, version
            yield {
                "type": "updates",
                "data": {
                    "agent": {
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "list_scoped_documents",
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
                                name="list_scoped_documents",
                                tool_call_id="call-list",
                            )
                        ]
                    }
                },
            }
            yield _message_stream_part("Done.")

    app.state.pdf_chat_graph = ToolGraph()
    project = (await client.post("/api/v1/projects", json={"name": "Tools"})).json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"document_ids": []},
        )
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Use a tool", "document_ids": []},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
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
    ]
    chunks = _ui_chunks(response.text)
    tool_input = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "tool-input-available"
    )
    assert tool_input["toolName"] == "list_scoped_documents"
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["metadata_json"]["ui_parts"][1]["state"] == "output-available"


async def test_step_events_ignore_stale_tool_part_index() -> None:
    persisted_ui_parts = [{"type": "step-start"}]
    events = [
        event
        async for event in _step_events_from_updates(
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content="[]",
                            name="list_scoped_documents",
                            tool_call_id="call-list",
                        )
                    ]
                }
            },
            active_steps={"call-list": "Listing documents"},
            active_tool_part_indexes={"call-list": 99},
            completed_steps=set(),
            persisted_ui_parts=persisted_ui_parts,
        )
    ]

    assert _chunk_types("".join(events)) == ["tool-output-available", "finish-step"]
    assert persisted_ui_parts == [{"type": "step-start"}]


async def test_step_events_title_read_file_tool() -> None:
    events = [
        event
        async for event in _step_events_from_updates(
            {
                "agent": {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "read_file",
                                    "args": {
                                        "document_id": "doc-1",
                                        "offset": 2,
                                        "limit": 5,
                                    },
                                    "id": "call-read",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    ]
                }
            },
            active_steps={},
            active_tool_part_indexes={},
            completed_steps=set(),
            persisted_ui_parts=[],
        )
    ]

    chunks = _ui_chunks("".join(events))
    tool_input = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "tool-input-available"
    )
    assert tool_input["toolName"] == "read_file"
    assert tool_input["title"] == "Reading PDF markdown"


async def test_compiled_chat_graph_streams_model_token_deltas(client, app) -> None:
    app.state.pdf_chat_graph = create_pdf_chat_agent(
        model=_StreamingChatModel(["Hello ", "compiled stream"]),
        checkpointer=InMemorySaver(),
    )
    project = (await client.post("/api/v1/projects", json={"name": "Compiled"})).json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"document_ids": []},
        )
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Stream through graph", "document_ids": []},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "text-start",
        "text-delta",
        "text-delta",
        "text-end",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["content"] == "Hello compiled stream"


async def test_rerun_replaces_latest_assistant_response(client, app) -> None:
    model = _CountingStreamingChatModel()
    app.state.pdf_chat_graph = create_pdf_chat_agent(
        model=model,
        checkpointer=InMemorySaver(),
    )
    project = (await client.post("/api/v1/projects", json={"name": "Rerun"})).json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"document_ids": []},
        )
    ).json()

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Explain reruns", "document_ids": []},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Explain reruns",
        "Answer 1: Explain reruns",
    ]

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[-1]['id']}/rerun/stream",
        json={"document_ids": []},
    )

    assert response.status_code == 200
    assert "Answer 2: Explain reruns" in response.text
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Explain reruns",
        "Answer 2: Explain reruns",
    ]

    state = await app.state.pdf_chat_graph.aget_state(
        {"configurable": {"thread_id": thread["id"]}}
    )
    checkpoint_contents = [
        message.content
        for message in state.values["messages"]
        if getattr(message, "type", None) in {"human", "ai"}
    ]
    assert checkpoint_contents == ["Explain reruns", "Answer 2: Explain reruns"]


async def test_edit_latest_user_message_rewrites_turn(client, app) -> None:
    model = _CountingStreamingChatModel()
    app.state.pdf_chat_graph = create_pdf_chat_agent(
        model=model,
        checkpointer=InMemorySaver(),
    )
    project = (await client.post("/api/v1/projects", json={"name": "Edit"})).json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"document_ids": []},
        )
    ).json()

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original text", "document_ids": []},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[0]['id']}/edit/stream",
        json={"message": "Edited text", "document_ids": []},
    )

    assert response.status_code == 200
    assert "Answer 2: Edited text" in response.text
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Edited text",
        "Answer 2: Edited text",
    ]

    state = await app.state.pdf_chat_graph.aget_state(
        {"configurable": {"thread_id": thread["id"]}}
    )
    checkpoint_contents = [
        message.content
        for message in state.values["messages"]
        if getattr(message, "type", None) in {"human", "ai"}
    ]
    assert checkpoint_contents == ["Edited text", "Answer 2: Edited text"]


async def test_edit_latest_user_message_uses_client_provided_run_message_id(
    client, app
) -> None:
    model = _CountingStreamingChatModel()
    app.state.pdf_chat_graph = create_pdf_chat_agent(
        model=model,
        checkpointer=InMemorySaver(),
    )
    project = (await client.post("/api/v1/projects", json={"name": "Client ID"})).json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"document_ids": []},
        )
    ).json()
    client_message_id = uuid4()

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={
            "message": "Original client-id text",
            "message_id": str(client_message_id),
            "document_ids": [],
        },
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[0]["id"] == str(client_message_id)

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{client_message_id}/edit/stream",
        json={"message": "Edited client-id text", "document_ids": []},
    )

    assert response.status_code == 200
    assert "Answer 2: Edited client-id text" in response.text
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Edited client-id text",
        "Answer 2: Edited client-id text",
    ]


async def test_rerun_and_edit_reject_non_latest_or_wrong_role(client) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Conflicts"})).json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"document_ids": []},
        )
    ).json()
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "First", "document_ids": []},
    )
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Second", "document_ids": []},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    rerun_response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[1]['id']}/rerun/stream",
        json={"document_ids": []},
    )
    edit_response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[1]['id']}/edit/stream",
        json={"message": "Wrong role", "document_ids": []},
    )

    assert rerun_response.status_code == 409
    assert edit_response.status_code == 409


def _message_stream_part(text: str) -> dict:
    return {
        "type": "messages",
        "data": (AIMessage(content=text), {"langgraph_node": "agent"}),
    }


class _StreamingChatModel(BaseChatModel):
    def __init__(self, chunks: list[str]) -> None:
        super().__init__()
        self._chunks = chunks

    @property
    def _llm_type(self) -> str:
        return "streaming-test-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content="".join(self._chunks)))
            ]
        )

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        del messages, stop, kwargs
        for text in self._chunks:
            chunk = AIMessageChunk(content=text)
            generation_chunk = ChatGenerationChunk(message=chunk)
            if run_manager is not None:
                await run_manager.on_llm_new_token(text, chunk=generation_chunk)
            yield generation_chunk

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        del tools, tool_choice, kwargs
        return self


class _CountingStreamingChatModel(_StreamingChatModel):
    def __init__(self) -> None:
        super().__init__([])
        self._calls = 0

    def _answer(self, messages: list[BaseMessage]) -> str:
        user_text = ""
        for message in reversed(messages):
            if getattr(message, "type", None) == "human":
                user_text = str(message.content)
                break
        return f"Answer {self._calls}: {user_text}"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        self._calls += 1
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content=self._answer(messages)))
            ]
        )

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        del stop, kwargs
        self._calls += 1
        answer = self._answer(messages)
        chunk = AIMessageChunk(content=answer)
        generation_chunk = ChatGenerationChunk(message=chunk)
        if run_manager is not None:
            await run_manager.on_llm_new_token(answer, chunk=generation_chunk)
        yield generation_chunk
