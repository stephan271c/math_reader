from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID, uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from sqlalchemy import select

from app.chat.models import ChatMessage
from app.observability.models import LlmUsageEvent, ObservabilityEvent
from tests.app.chat_streaming_helpers import (
    _create_chat_thread,
    _install_test_pdf_chat_agent,
)


RAW_PROVIDER_USAGE = {
    "prompt_tokens": 10,
    "completion_tokens": 4,
    "total_tokens": 14,
    "prompt_tokens_details": {"cached_tokens": 3},
    "completion_tokens_details": {"reasoning_tokens": 2},
}


class _UsageStreamingChatModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "usage-streaming-test-model"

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
                ChatGeneration(
                    message=AIMessage(
                        content="Observed usage.",
                        usage_metadata={
                            "input_tokens": 10,
                            "output_tokens": 4,
                            "total_tokens": 14,
                            "input_token_details": {"cache_read": 3},
                            "output_token_details": {"reasoning": 2},
                        },
                        response_metadata={
                            "model_name": "usage-model",
                            "token_usage": RAW_PROVIDER_USAGE,
                        },
                    )
                )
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
        text_chunk = ChatGenerationChunk(
            message=AIMessageChunk(content="Observed usage.")
        )
        if run_manager is not None:
            await run_manager.on_llm_new_token("Observed usage.", chunk=text_chunk)
        yield text_chunk

        usage_chunk = ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 4,
                    "total_tokens": 14,
                    "input_token_details": {"cache_read": 3},
                    "output_token_details": {"reasoning": 2},
                },
                response_metadata={
                    "model_name": "usage-model",
                    "token_usage": RAW_PROVIDER_USAGE,
                },
            )
        )
        if run_manager is not None:
            await run_manager.on_llm_new_token("", chunk=usage_chunk)
        yield usage_chunk

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        del tools, tool_choice, kwargs
        return self


async def test_retained_chat_run_persists_correlated_usage_and_timing(
    client,
    app,
    session_factory,
) -> None:
    _install_test_pdf_chat_agent(app, model=_UsageStreamingChatModel())
    project = (
        await client.post("/api/v1/projects", json={"name": "Chat observability"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    message_id = uuid4()
    streamed = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json={
            "id": thread["id"],
            "trigger": "submit-message",
            "message": {
                "id": str(message_id),
                "role": "user",
                "parts": [{"type": "text", "text": "Track detached usage"}],
            },
            "selections": [],
            "workspaceState": {
                "openDocumentIds": [],
                "activeDocumentId": None,
                "pageByDocumentId": {},
            },
        },
        headers={"X-Request-ID": "req_chat_usage"},
    )

    assert streamed.status_code == 200
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human", "ai"]
    assert messages[0]["id"] == str(message_id)
    assistant = messages[1]

    async with session_factory() as session:
        assistant_row = await session.get(ChatMessage, UUID(assistant["id"]))
        assert assistant_row is not None
        assert assistant_row.turn_id is not None
        turn_id = str(assistant_row.turn_id)
        usage_events = (await session.scalars(select(LlmUsageEvent))).all()
        timing_events = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.event_type == "chat.stream"
                )
            )
        ).all()

    assert len(usage_events) == 1
    usage_event = usage_events[0]
    assert usage_event.request_id == "req_chat_usage"
    assert str(usage_event.project_id) == project["id"]
    assert str(usage_event.thread_id) == thread["id"]
    assert str(usage_event.chat_message_id) == assistant["id"]
    assert str(usage_event.chat_turn_id) == turn_id
    assert usage_event.llm_call_id is not None
    assert usage_event.operation == "pdf_chat"
    assert usage_event.provider == "usage-streaming-test-model"
    assert usage_event.success is True
    assert usage_event.input_tokens == 10
    assert usage_event.cached_input_tokens == 3
    assert usage_event.output_tokens == 4
    assert usage_event.reasoning_tokens == 2
    assert usage_event.total_tokens == 14
    assert usage_event.raw_usage_json == RAW_PROVIDER_USAGE

    assert len(timing_events) == 1
    timing_event = timing_events[0]
    assert timing_event.request_id == "req_chat_usage"
    assert str(timing_event.project_id) == project["id"]
    assert str(timing_event.thread_id) == thread["id"]
    assert str(timing_event.chat_message_id) == assistant["id"]
    assert str(timing_event.chat_turn_id) == turn_id
    assert timing_event.status == "completed"
    assert timing_event.level == "info"
    assert timing_event.payload_json == {"status": "completed"}
    assert timing_event.error_message is None
    assert timing_event.duration_ms is not None
