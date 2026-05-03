from __future__ import annotations

from collections.abc import AsyncIterator
from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage


def _sse_events(body: str) -> list[tuple[str, str]]:
    events: list[tuple[str, str]] = []
    for block in body.strip().split("\n\n"):
        event_name = ""
        data = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = line.removeprefix("data: ")
        if event_name:
            events.append((event_name, data))
    return events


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
    first_events = _sse_events(first.text)
    assert [event for event, _ in first_events] == [
        "message_start",
        "text_delta",
        "message_end",
        "done",
    ]
    assert "Echo: Hello graph" in first.text

    messages = (await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")).json()
    assert [message["role"] for message in messages] == ["human", "ai"]
    assert messages[0]["content"] == "Hello graph"
    assert messages[1]["content"] == "Echo: Hello graph"

    second = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Second turn", "document_ids": []},
    )
    assert second.status_code == 200
    assert "Echo: Second turn" in second.text

    messages = (await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")).json()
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

    threads = (await client.get(f"/api/v1/projects/{project['id']}/chat/threads")).json()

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
        json={"message": "Explain this", "document_ids": [], "selection": selection},
    )

    assert response.status_code == 200
    assert "Selection: selected integral" in response.text
    assert graph.context is not None
    assert graph.context["project_id"] == project["id"]
    assert graph.context["selection"] == selection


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
    assert [event for event, _ in _sse_events(response.text)] == [
        "error",
        "done",
    ]
    assert "bad llm configuration" in response.text

    messages = (await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")).json()
    assert [message["role"] for message in messages] == ["human"]
    assert messages[0]["content"] == "This should fail"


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
    events = _sse_events(response.text)
    assert [event for event, _ in events] == [
        "message_start",
        "text_delta",
        "text_delta",
        "message_end",
        "done",
    ]
    assert "Hello stream" in response.text

    messages = (await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")).json()
    assert messages[-1]["content"] == "Hello stream"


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
    assert [event for event, _ in _sse_events(response.text)] == [
        "step_start",
        "step_end",
        "message_start",
        "text_delta",
        "message_end",
        "done",
    ]


def _message_stream_part(text: str) -> dict:
    return {
        "type": "messages",
        "data": (AIMessage(content=text), {"langgraph_node": "agent"}),
    }
