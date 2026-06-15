from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.pdf_chat import create_pdf_chat_agent
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.streaming.langchain_adapter import AGENT_RUNTIME_STEP_METADATA_KEY


_STREAM_ERROR_CHUNK_TYPES = ("start", "error", "finish", "[DONE]")
_EMPTY_SUCCESS_CHUNK_TYPES = ("start", "message-metadata", "finish", "[DONE]")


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


def assert_stream_error_chunks(
    body: str,
    *,
    error_text: str,
    expected_types: list[str] | tuple[str, ...] = _STREAM_ERROR_CHUNK_TYPES,
) -> None:
    chunks = _ui_chunks(body)
    assert [
        chunk if isinstance(chunk, str) else chunk["type"] for chunk in chunks
    ] == list(expected_types)
    assert chunks[0] == _expected_start_chunk(chunks[0])
    assert chunks[-1] == "[DONE]"
    assert chunks[-2] == {"type": "finish", "finishReason": "error"}

    error_chunks = [
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk.get("type") == "error"
    ]
    assert error_chunks == [{"type": "error", "errorText": error_text}]

    for chunk in chunks[1:-2]:
        if isinstance(chunk, dict) and chunk["type"] in {"start-step", "finish-step"}:
            assert chunk == {"type": chunk["type"]}


def assert_empty_success_chunks(body: str) -> None:
    chunks = _ui_chunks(body)
    assert [
        chunk if isinstance(chunk, str) else chunk["type"] for chunk in chunks
    ] == list(_EMPTY_SUCCESS_CHUNK_TYPES)
    start_chunk = _expected_start_chunk(chunks[0])
    assert chunks[0] == start_chunk
    assert chunks[1] == {
        "type": "message-metadata",
        "messageMetadata": start_chunk["messageMetadata"],
    }
    assert chunks[2] == {"type": "finish", "finishReason": "stop"}
    assert chunks[3] == "[DONE]"


def _expected_start_chunk(chunk: dict | str) -> dict[str, Any]:
    assert isinstance(chunk, dict)
    assert set(chunk) == {"type", "messageId", "messageMetadata"}
    assert chunk["type"] == "start"
    message_id = chunk["messageId"]
    assert isinstance(message_id, str)
    UUID(message_id)
    assert chunk["messageMetadata"] == {"backend_message_id": message_id}
    return {
        "type": "start",
        "messageId": message_id,
        "messageMetadata": {"backend_message_id": message_id},
    }


def _message_stream_part(text: str) -> dict:
    return {
        "type": "messages",
        "data": (AIMessage(content=text), {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"}),
    }


def _install_test_pdf_chat_agent(app, *, model: BaseChatModel):
    checkpointer = create_memory_checkpointer()
    agent = create_pdf_chat_agent(
        model=model,
        checkpointer=checkpointer,
    )
    app.state.pdf_chat_agent = agent
    app.state.pdf_chat_checkpoint_history = PdfChatCheckpointHistory(
        checkpointer=checkpointer
    )
    return agent


def _service_request(app) -> Any:
    return type("Request", (), {"app": app})()


async def _create_chat_thread(
    client,
    project_id: str,
    *,
    title: str = "Test chat",
) -> dict[str, Any]:
    response = await client.post(
        f"/api/v1/projects/{project_id}/chat/threads",
        json={"title": title},
    )
    assert response.status_code == 201
    return response.json()


class _FailingAgent:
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
        raise RuntimeError("bad llm configuration")
        yield {}


class _EmptyAgent:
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
