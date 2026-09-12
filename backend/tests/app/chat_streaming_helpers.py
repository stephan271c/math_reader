from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import suppress
from typing import Any
from uuid import UUID, uuid4

from fastapi import Request
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpoint_forking import PdfChatCheckpointForker
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.routes import stream_chat_response
from app.chat.runs.retained import RetainedChatRunAdmission
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.schemas import ChatStreamRequest
from app.chat.streaming.protocol import StreamChunk
from app.chat.streaming.langchain_adapter import AGENT_RUNTIME_STEP_METADATA_KEY
from app.observability.contracts import DiagnosticEvent
from tests.app.chat_agent_helpers import (
    _prepared_pdf_chat_context,
    create_test_pdf_chat_agent,
)
from tests.app.observability.recording import diagnostic_events


_EMPTY_SUCCESS_CHUNK_TYPES = ("start", "finish", "[DONE]")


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


def assert_chunk_types(body: str, expected: list[str] | tuple[str, ...]) -> None:
    assert _chunk_types(body) == list(expected)


def assert_empty_success_chunks(body: str) -> None:
    chunks = _ui_chunks(body)
    assert [
        chunk if isinstance(chunk, str) else chunk["type"] for chunk in chunks
    ] == list(_EMPTY_SUCCESS_CHUNK_TYPES)
    _expected_start_chunk(chunks[0])
    assert chunks[1] == {"type": "finish", "finishReason": "stop"}
    assert chunks[2] == "[DONE]"


def _expected_start_chunk(chunk: dict | str) -> dict[str, Any]:
    assert isinstance(chunk, dict)
    assert set(chunk) in (
        {"type", "messageId"},
        {"type", "messageId", "messageMetadata"},
    )
    assert chunk["type"] == "start"
    message_id = chunk["messageId"]
    assert isinstance(message_id, str)
    UUID(message_id)
    if "messageMetadata" in chunk:
        assert set(chunk["messageMetadata"]) == {"citation_context"}
    return chunk


def _message_stream_part(text: str) -> dict:
    return {
        "type": "messages",
        "data": (AIMessage(content=text), {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"}),
    }


def _install_test_pdf_chat_agent(app, *, model: BaseChatModel):
    checkpointer = create_memory_checkpointer()
    agent = create_test_pdf_chat_agent(
        model=model,
        checkpointer=checkpointer,
    )
    app.state.pdf_chat_agent = agent
    app.state.pdf_chat_checkpoint_history = PdfChatCheckpointHistory(
        agent=agent, checkpointer=checkpointer
    )
    app.state.pdf_chat_checkpoint_forker = PdfChatCheckpointForker(
        agent=agent, checkpoint_history=app.state.pdf_chat_checkpoint_history
    )
    return agent


async def _create_chat_thread(
    client,
    project_id: str,
    *,
    title: str = "Test chat",
) -> dict[str, Any]:
    response = await client.post(
        f"/api/v1/projects/{project_id}/chat/threads",
        headers={"Idempotency-Key": f"test-create-{uuid4()}"},
        json={"title": title},
    )
    assert response.status_code == 200
    return response.json()


def _submit_body(
    text: str,
    **extra,
) -> dict[str, object]:
    return {
        "command": "submit",
        "text": text,
        "selections": [],
        "workspaceState": {
            "openDocumentIds": [],
            "activeDocumentId": None,
            "pageByDocumentId": {},
        },
        **extra,
    }


def _edit_body(target_message_id: str, text: str, **extra) -> dict[str, object]:
    return {
        "command": "edit",
        "targetMessageId": target_message_id,
        "text": text,
        "workspaceState": {
            "openDocumentIds": [],
            "activeDocumentId": None,
            "pageByDocumentId": {},
        },
        **extra,
    }


def _regenerate_body(target_message_id: str, **extra) -> dict[str, object]:
    return {
        "command": "regenerate",
        "targetMessageId": target_message_id,
        **extra,
    }


async def _new_thread(client, name: str) -> dict:
    project = (await client.post("/api/v1/projects", json={"name": name})).json()
    return await _create_chat_thread(client, project["id"])


async def _messages(client, thread_id: str) -> list[dict]:
    response = await client.get(f"/api/v1/chat/threads/{thread_id}/messages")
    assert response.status_code == 200
    return response.json()["messages"]


async def _chat_stream_timing_events(
    session_factory,
    thread_id: UUID,
) -> list[DiagnosticEvent]:
    """Return captured stream diagnostics through the former query helper seam."""

    del session_factory
    return [
        event
        for event in diagnostic_events
        if event.event_name == "chat.stream"
        and event.correlation.thread_id == thread_id
    ]


async def _cancel_unsettled_task(task: asyncio.Task[Any] | None) -> None:
    if task is None:
        return
    if not task.done():
        task.cancel()
    done, _pending = await asyncio.wait((task,), timeout=1)
    settlement_timed_out = task not in done
    if settlement_timed_out:
        task.cancel()
    with suppress(asyncio.CancelledError):
        await task
    if settlement_timed_out:
        raise AssertionError("cancelled task did not settle within 1 second")


async def _direct_stream_response(
    app,
    thread_id: UUID,
    body: dict[str, object],
):
    request = Request({"type": "http", "app": app, "headers": []})
    request.state.request_id = f"req-{thread_id}"
    async with app.state.session_factory() as session:
        return await stream_chat_response(
            thread_id=thread_id,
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


async def _start_test_retained_run(
    app,
    *,
    project_id: UUID,
    thread_id: UUID,
    stream_factory: Callable[[PreparedChatRun], AsyncGenerator[StreamChunk, None]],
) -> RetainedChatRunAdmission:
    """Install a controlled producer in the real app lifecycle manager."""

    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_prepared_pdf_chat_context(project_id=project_id),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def prepare(_session) -> PreparedChatRun:
        return prepared

    def managed_stream(
        run: PreparedChatRun,
        _execution: object,
    ) -> AsyncGenerator[StreamChunk, None]:
        return stream_factory(run)

    return await app.state.retained_chat_run_manager.start(
        thread_id=thread_id,
        project_id=project_id,
        request_id=f"controlled-{thread_id}",
        prepare=prepare,
        stream_factory=managed_stream,
    )


class _FailingAgent:
    def __init__(self, message: str = "bad llm configuration") -> None:
        self._message = message

    async def aseed_turn_input(
        self,
        agent_input: PdfTurnAgentInput,
        config: dict,
    ) -> dict:
        del agent_input
        stored = {**config, "configurable": dict(config["configurable"])}
        stored["configurable"]["checkpoint_id"] = str(uuid4())
        return stored

    async def astream(
        self,
        agent_input: PdfTurnAgentInput | None,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> AsyncIterator[dict]:
        del agent_input, config, context, stream_mode, version
        raise RuntimeError(self._message)
        yield {}


class _EmptyAgent:
    async def aseed_turn_input(
        self,
        agent_input: PdfTurnAgentInput,
        config: dict,
    ) -> dict:
        del agent_input
        stored = {**config, "configurable": dict(config["configurable"])}
        stored["configurable"]["checkpoint_id"] = str(uuid4())
        return stored

    async def astream(
        self,
        agent_input: PdfTurnAgentInput | None,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> AsyncIterator[dict]:
        del agent_input, config, context, stream_mode, version
        if False:
            yield {}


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


class _ReasoningStreamingChatModel(_StreamingChatModel):
    def __init__(self) -> None:
        super().__init__([])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        del messages, stop, kwargs
        chunks = [
            AIMessageChunk(
                content=[
                    {"type": "reasoning", "reasoning": "Plan exactly."},
                    {"type": "text", "text": "Answer with trace"},
                ]
            )
        ]
        for chunk in chunks:
            generation_chunk = ChatGenerationChunk(message=chunk)
            if run_manager is not None:
                await run_manager.on_llm_new_token("", chunk=generation_chunk)
            yield generation_chunk


class _GatedStreamingChatModel(_StreamingChatModel):
    def __init__(self) -> None:
        super().__init__(["partial"])
        self._started: defaultdict[tuple[str, int], asyncio.Event] = defaultdict(
            asyncio.Event
        )
        self._closed: defaultdict[tuple[str, int], asyncio.Event] = defaultdict(
            asyncio.Event
        )
        self._release: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self._calls: defaultdict[str, int] = defaultdict(int)

    @staticmethod
    def _latest_human_text(messages: list[BaseMessage]) -> str:
        for message in reversed(messages):
            if getattr(message, "type", None) == "human":
                return str(message.content)
        raise AssertionError("test model expected a human message")

    @property
    def started(self) -> defaultdict[tuple[str, int], asyncio.Event]:
        return self._started

    @property
    def closed(self) -> defaultdict[tuple[str, int], asyncio.Event]:
        return self._closed

    @property
    def release(self) -> defaultdict[str, asyncio.Event]:
        return self._release

    @property
    def calls(self) -> defaultdict[str, int]:
        return self._calls

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        del stop, kwargs
        prompt = self._latest_human_text(messages)
        self._calls[prompt] += 1
        call_number = self._calls[prompt]
        self._started[(prompt, call_number)].set()
        try:
            text = self._chunks[0]
            chunk = AIMessageChunk(content=text)
            generation_chunk = ChatGenerationChunk(message=chunk)
            if run_manager is not None:
                await run_manager.on_llm_new_token(text, chunk=generation_chunk)
            yield generation_chunk
            await self._release[prompt].wait()
        finally:
            self._closed[(prompt, call_number)].set()
