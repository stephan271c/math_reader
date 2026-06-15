from __future__ import annotations

from collections.abc import AsyncIterator
import inspect
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain.agents.middleware import ModelResponse
from sqlalchemy import select

import app.chat.observability as chat_observability
from app.chat.observability import ChatObservabilityRecorder, record_chat_stream_timing
from app.chat.runs.service import PreparedChatRun
from app.chat.streaming.response import _agent_context_with_observability
from app.core.config import Settings
from app.observability.contracts import (
    CorrelationSnapshot,
    LlmUsageRecord,
    ObservabilityEventRecord,
)
from app.observability.models import LlmUsageEvent, ObservabilityEvent

from tests.app.chat_agent_helpers import _pdf_chat_context
from tests.app.chat_streaming_helpers import (
    _create_chat_thread,
    _install_test_pdf_chat_agent,
    _ui_chunks,
)


RAW_PROVIDER_USAGE = {
    "prompt_tokens": 10,
    "completion_tokens": 4,
    "total_tokens": 14,
    "prompt_tokens_details": {"cached_tokens": 3},
    "completion_tokens_details": {"reasoning_tokens": 2},
}


@pytest.mark.parametrize(("now", "expected"), ((10.0124, 12), (10.0, 0)))
def test_chat_duration_ms_returns_rounded_elapsed_time(
    monkeypatch,
    now: float,
    expected: int,
) -> None:
    monkeypatch.setattr(chat_observability, "perf_counter", lambda: now)

    assert chat_observability.duration_ms(10.0) == expected


def test_chat_duration_ms_rejects_negative_elapsed_time(monkeypatch) -> None:
    monkeypatch.setattr(chat_observability, "perf_counter", lambda: 9.999)

    with pytest.raises(ValueError, match="Impossible negative duration_ms"):
        chat_observability.duration_ms(10.0)


def test_agent_context_with_observability_requires_routed_ids() -> None:
    thread_id = uuid4()
    message_id = uuid4()
    turn_id = uuid4()
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=turn_id,
        agent_input={"messages": []},
        title_text="Track usage",
        context=_pdf_chat_context(project_id=str(uuid4())),
    )

    context = _agent_context_with_observability(
        prepared=prepared,
        correlation=CorrelationSnapshot(
            request_id="req_agent_context",
            thread_id=thread_id,
            chat_message_id=message_id,
            chat_turn_id=turn_id,
        ),
    )

    assert context["project_id"] == prepared.context["project_id"]
    assert context["observabilityRequestId"] == "req_agent_context"
    assert context["observabilityThreadId"] == str(thread_id)
    assert context["observabilityChatMessageId"] == str(message_id)
    assert context["observabilityChatTurnId"] == str(turn_id)


@pytest.mark.parametrize(
    ("correlation", "field_label"),
    (
        (
            CorrelationSnapshot(
                thread_id=uuid4(),
                chat_message_id=uuid4(),
                chat_turn_id=uuid4(),
            ),
            "request id",
        ),
        (
            CorrelationSnapshot(
                request_id="req_agent_context",
                chat_message_id=uuid4(),
                chat_turn_id=uuid4(),
            ),
            "thread_id",
        ),
        (
            CorrelationSnapshot(
                request_id="req_agent_context",
                thread_id=uuid4(),
                chat_turn_id=uuid4(),
            ),
            "chat_message_id",
        ),
        (
            CorrelationSnapshot(
                request_id="req_agent_context",
                thread_id=uuid4(),
                chat_message_id=uuid4(),
            ),
            "chat_turn_id",
        ),
    ),
)
def test_agent_context_with_observability_rejects_incomplete_correlation(
    correlation: CorrelationSnapshot,
    field_label: str,
) -> None:
    prepared = PreparedChatRun(
        thread_id=uuid4(),
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        title_text="Track usage",
        context=_pdf_chat_context(project_id=str(uuid4())),
    )

    with pytest.raises(RuntimeError, match=field_label):
        _agent_context_with_observability(
            prepared=prepared,
            correlation=correlation,
        )


async def test_chat_stream_timing_accepts_minimal_event_recorder() -> None:
    class _FakeStreamTimingRecorder:
        def __init__(self) -> None:
            self.records: list[ObservabilityEventRecord] = []

        async def record_event_record(
            self,
            record: ObservabilityEventRecord,
            *,
            raise_on_error: bool = False,
        ) -> None:
            del raise_on_error
            self.records.append(record)

    service = _FakeStreamTimingRecorder()
    correlation = CorrelationSnapshot(request_id="req_stream_timing")

    await record_chat_stream_timing(
        service=service,
        correlation=correlation,
        status="completed",
        duration_ms=1,
    )

    assert len(service.records) == 1
    record = service.records[0]
    assert record.event_type == "chat.stream"
    assert record.correlation == correlation
    assert record.status == "completed"
    assert record.level == "info"
    assert record.payload_json == {"status": "completed"}


async def test_chat_stream_timing_recorder_failure_does_not_raise() -> None:
    class _BrokenStreamTimingRecorder:
        async def record_event_record(
            self,
            record: ObservabilityEventRecord,
            *,
            raise_on_error: bool = False,
        ) -> None:
            del record, raise_on_error
            raise RuntimeError("db unavailable")

    await record_chat_stream_timing(
        service=_BrokenStreamTimingRecorder(),
        correlation=CorrelationSnapshot(request_id="req_stream_timing"),
        status="completed",
        duration_ms=1,
    )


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


class _FailingStreamingChatModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "failing-streaming-test-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        raise RuntimeError("model unavailable")

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        del messages, stop, run_manager, kwargs
        raise RuntimeError("model unavailable")
        yield ChatGenerationChunk(message=AIMessageChunk(content=""))

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        del tools, tool_choice, kwargs
        return self


async def test_streaming_chat_records_one_llm_usage_event_at_completion(
    client,
    app,
    session_factory,
) -> None:
    _install_test_pdf_chat_agent(app, model=_UsageStreamingChatModel())
    project = (
        await client.post("/api/v1/projects", json={"name": "Chat observability"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Track usage"},
        headers={"X-Request-ID": "req_chat_usage"},
    )

    assert response.status_code == 200
    chunks = _ui_chunks(response.text)
    start_chunk = chunks[0]
    assert isinstance(start_chunk, dict)

    async with session_factory() as session:
        usage_events = (await session.scalars(select(LlmUsageEvent))).all()
        stream_events = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.event_type == "chat.stream"
                )
            )
        ).all()

    assert len(usage_events) == 1
    usage_event = usage_events[0]
    assert usage_event.request_id == "req_chat_usage"
    assert str(usage_event.thread_id) == thread["id"]
    assert str(usage_event.chat_message_id) == start_chunk["messageId"]
    assert usage_event.chat_turn_id is not None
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
    assert usage_event.cost_source == "unavailable"

    assert len(stream_events) == 1
    stream_event = stream_events[0]
    assert stream_event.request_id == "req_chat_usage"
    assert str(stream_event.thread_id) == thread["id"]
    assert str(stream_event.chat_message_id) == start_chunk["messageId"]
    assert stream_event.status == "completed"
    assert stream_event.level == "info"
    assert stream_event.payload_json == {"status": "completed"}
    assert stream_event.duration_ms is not None


async def test_streaming_chat_records_failed_model_call_and_stream_timing(
    client,
    app,
    session_factory,
) -> None:
    _install_test_pdf_chat_agent(app, model=_FailingStreamingChatModel())
    project = (
        await client.post("/api/v1/projects", json={"name": "Chat failure"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Fail"},
        headers={"X-Request-ID": "req_chat_failure"},
    )

    assert response.status_code == 200
    assert '"type":"error"' in response.text

    async with session_factory() as session:
        usage_event = (await session.scalars(select(LlmUsageEvent))).one()
        stream_event = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.event_type == "chat.stream"
                )
            )
        ).one()

    assert usage_event.request_id == "req_chat_failure"
    assert str(usage_event.thread_id) == thread["id"]
    assert usage_event.success is False
    assert usage_event.error_type == "RuntimeError"
    assert usage_event.error_message == "model unavailable"
    assert usage_event.input_tokens is None
    assert usage_event.cost_source == "unavailable"

    assert stream_event.request_id == "req_chat_failure"
    assert str(stream_event.thread_id) == thread["id"]
    assert stream_event.status == "failed"
    assert stream_event.level == "error"
    assert stream_event.error_type == "ChatStreamError"
    assert stream_event.error_message == "model unavailable"
    assert stream_event.payload_json == {"status": "failed"}


async def test_chat_llm_observability_db_failure_does_not_raise(
    monkeypatch,
    session_factory,
) -> None:
    class _BrokenObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_llm_usage_record(self, *args, **kwargs) -> None:
            raise RuntimeError("db unavailable")

    monkeypatch.setattr(
        "app.chat.observability.ObservabilityService",
        _BrokenObservabilityService,
    )
    recorder = ChatObservabilityRecorder(
        session_factory,
        Settings(_env_file=None),
        correlation=CorrelationSnapshot(),
    )

    await recorder.record_model_success(
        model=_UsageStreamingChatModel(),
        response=ModelResponse(
            result=[
                AIMessage(
                    content="Observed usage.",
                    usage_metadata={
                        "input_tokens": 1,
                        "output_tokens": 1,
                        "total_tokens": 2,
                    },
                )
            ]
        ),
        llm_call_id="llm_failure_tolerance",
        duration_ms=1,
    )


def test_chat_llm_usage_recorder_uses_typed_record_boundary() -> None:
    assert not hasattr(ChatObservabilityRecorder, "_record_llm_usage")
    signature = inspect.signature(ChatObservabilityRecorder._record_llm_usage_record)
    assert signature.parameters["record"].annotation in {
        LlmUsageRecord,
        "LlmUsageRecord",
    }
