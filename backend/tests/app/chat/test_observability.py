from __future__ import annotations

import inspect
from uuid import uuid4

import pytest
from langchain.agents.middleware import ModelResponse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatResult

from app.chat.observability import ChatObservabilityRecorder, record_chat_stream_timing
from app.chat.runs.service import PreparedChatRun
from app.chat.streaming.response import _agent_context_with_observability
from app.core.config import Settings
from app.observability.contracts import (
    CorrelationSnapshot,
    LlmUsageRecord,
    ObservabilityEventRecord,
)
from app.observability.service import ObservabilityService
from tests.app.chat_agent_helpers import _pdf_chat_context


RAW_PROVIDER_USAGE = {
    "prompt_tokens": 10,
    "completion_tokens": 4,
    "total_tokens": 14,
    "prompt_tokens_details": {"cached_tokens": 3},
    "completion_tokens_details": {"reasoning_tokens": 2},
}


class _UsageChatModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "usage-test-model"

    def _generate(self, *args, **kwargs) -> ChatResult:
        raise NotImplementedError

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        del tools, tool_choice, kwargs
        return self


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


async def test_chat_stream_timing_records_event_shape() -> None:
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
        status="failed",
        duration_ms=3,
        error_type="ChatStreamError",
        error_message="model unavailable",
    )

    assert len(service.records) == 1
    record = service.records[0]
    assert record.event_type == "chat.stream"
    assert record.correlation == correlation
    assert record.status == "failed"
    assert record.level == "error"
    assert record.duration_ms == 3
    assert record.error_type == "ChatStreamError"
    assert record.error_message == "model unavailable"
    assert record.payload_json == {"status": "failed"}


async def test_chat_stream_timing_db_failure_does_not_raise() -> None:
    class BrokenSessionFactory:
        def __call__(self):
            raise RuntimeError("db unavailable")

    await record_chat_stream_timing(
        service=ObservabilityService(BrokenSessionFactory(), Settings(_env_file=None)),
        correlation=CorrelationSnapshot(request_id="req_stream_timing"),
        status="completed",
        duration_ms=1,
    )


async def test_chat_stream_timing_propagates_mapping_errors(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SentinelMappingError(RuntimeError):
        pass

    def fail_event_mapping(self: CorrelationSnapshot) -> dict[str, object]:
        raise SentinelMappingError("chat stream mapping bug")

    monkeypatch.setattr(
        CorrelationSnapshot,
        "to_event_db_kwargs",
        fail_event_mapping,
    )

    with pytest.raises(SentinelMappingError, match="chat stream mapping bug"):
        await record_chat_stream_timing(
            service=ObservabilityService(session_factory, Settings(_env_file=None)),
            correlation=CorrelationSnapshot(request_id="req_stream_timing"),
            status="completed",
            duration_ms=1,
        )


async def test_chat_llm_usage_recorder_maps_success_with_fakes(
    monkeypatch: pytest.MonkeyPatch,
    session_factory,
) -> None:
    records: list[LlmUsageRecord] = []

    class _FakeObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_llm_usage_record(self, record: LlmUsageRecord) -> None:
            records.append(record)

    monkeypatch.setattr(
        "app.chat.observability.ObservabilityService",
        _FakeObservabilityService,
    )
    thread_id = uuid4()
    message_id = uuid4()
    turn_id = uuid4()
    recorder = ChatObservabilityRecorder(
        session_factory,
        Settings(_env_file=None),
        correlation=CorrelationSnapshot(
            request_id="req_chat_usage",
            thread_id=thread_id,
            chat_message_id=message_id,
            chat_turn_id=turn_id,
        ),
    )

    await recorder.record_model_success(
        model=_UsageChatModel(),
        response=ModelResponse(
            result=[
                AIMessage(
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
            ]
        ),
        llm_call_id="llm_success",
        duration_ms=5,
    )

    assert len(records) == 1
    record = records[0]
    assert record.operation == "pdf_chat"
    assert record.success is True
    assert record.correlation.request_id == "req_chat_usage"
    assert record.correlation.thread_id == thread_id
    assert record.correlation.chat_message_id == message_id
    assert record.correlation.chat_turn_id == turn_id
    assert record.correlation.llm_call_id == "llm_success"
    assert record.provider == "usage-test-model"
    assert record.model == "usage-model"
    assert record.input_tokens == 10
    assert record.cached_input_tokens == 3
    assert record.output_tokens == 4
    assert record.reasoning_tokens == 2
    assert record.total_tokens == 14
    assert record.raw_usage_json == RAW_PROVIDER_USAGE
    assert record.cost_source == "unavailable"


async def test_chat_llm_usage_recorder_maps_failed_model_call_with_fakes(
    monkeypatch: pytest.MonkeyPatch,
    session_factory,
) -> None:
    records: list[LlmUsageRecord] = []

    class _FakeObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_llm_usage_record(self, record: LlmUsageRecord) -> None:
            records.append(record)

    monkeypatch.setattr(
        "app.chat.observability.ObservabilityService",
        _FakeObservabilityService,
    )
    recorder = ChatObservabilityRecorder(
        session_factory,
        Settings(_env_file=None),
        correlation=CorrelationSnapshot(request_id="req_chat_failure"),
    )

    await recorder.record_model_failure(
        model=_UsageChatModel(),
        llm_call_id="llm_failure",
        duration_ms=7,
        exc=RuntimeError("model unavailable"),
    )

    assert len(records) == 1
    record = records[0]
    assert record.operation == "pdf_chat"
    assert record.success is False
    assert record.correlation.request_id == "req_chat_failure"
    assert record.correlation.llm_call_id == "llm_failure"
    assert record.provider == "usage-test-model"
    assert record.error_type == "RuntimeError"
    assert record.error_message == "model unavailable"
    assert record.input_tokens is None
    assert record.cost_source == "unavailable"


async def test_chat_llm_observability_db_failure_does_not_raise() -> None:
    class BrokenSessionFactory:
        def __call__(self):
            raise RuntimeError("db unavailable")

    recorder = ChatObservabilityRecorder(
        BrokenSessionFactory(),
        Settings(_env_file=None),
        correlation=CorrelationSnapshot(),
    )

    await recorder.record_model_success(
        model=_UsageChatModel(),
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


async def test_chat_llm_usage_recorder_propagates_mapping_errors(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SentinelMappingError(RuntimeError):
        pass

    def fail_llm_usage_mapping(self: CorrelationSnapshot) -> dict[str, object]:
        raise SentinelMappingError("chat llm usage mapping bug")

    monkeypatch.setattr(
        CorrelationSnapshot,
        "to_llm_usage_db_kwargs",
        fail_llm_usage_mapping,
    )
    recorder = ChatObservabilityRecorder(
        session_factory,
        Settings(_env_file=None),
        correlation=CorrelationSnapshot(request_id="req_chat_failure"),
    )

    with pytest.raises(SentinelMappingError, match="chat llm usage mapping bug"):
        await recorder.record_model_failure(
            model=_UsageChatModel(),
            llm_call_id="llm_mapping_failure",
            duration_ms=1,
            exc=RuntimeError("model unavailable"),
        )


def test_chat_llm_usage_recorder_uses_typed_record_boundary() -> None:
    assert not hasattr(ChatObservabilityRecorder, "_record_llm_usage")
    signature = inspect.signature(ChatObservabilityRecorder._record_llm_usage_record)
    assert signature.parameters["record"].annotation in {
        LlmUsageRecord,
        "LlmUsageRecord",
    }
