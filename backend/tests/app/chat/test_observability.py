from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
import logging
from uuid import uuid4

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatResult
from langgraph.runtime import Runtime

from app.chat.agent.pdf_chat import RecordPdfChatModelCallMiddleware
from app.chat.agent.provider_retry import ProviderRetryKind
import app.chat.agent.pdf_chat as pdf_chat_module
import app.chat.observability as chat_observability_module
from app.chat.observability import (
    CHAT_PROVIDER_RETRY_EVENT_TYPE,
    ChatObservabilityRecorder,
    record_chat_stream_timing,
)
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.streaming.response import _agent_context_with_correlation
from app.observability.contracts import (
    CorrelationSnapshot,
    DiagnosticEvent,
)
import app.observability.llm_usage as llm_usage_module
from tests.app.chat_agent_helpers import (
    _pdf_chat_model_call_context,
    _prepared_pdf_chat_context,
)
from tests.app.observability.recording import llm_usage_records


class _UsageChatModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "usage-test-model"

    def _generate(self, *args, **kwargs) -> ChatResult:
        raise NotImplementedError

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        del tools, tool_choice, kwargs
        return self


class _ThrowingMessageHandler(logging.Handler):
    def __init__(self, message: str) -> None:
        super().__init__()
        self._message = message

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage() == self._message:
            raise RuntimeError("fallback warning emission unavailable")


@contextmanager
def _throwing_message_log_sink(
    target_logger: logging.Logger,
    message: str,
) -> Iterator[None]:
    handler = _ThrowingMessageHandler(message)
    original_level = target_logger.level
    target_logger.setLevel(logging.WARNING)
    target_logger.addHandler(handler)
    try:
        yield
    finally:
        target_logger.removeHandler(handler)
        target_logger.setLevel(original_level)


def test_agent_context_with_correlation_requires_routed_ids() -> None:
    thread_id = uuid4()
    message_id = uuid4()
    turn_id = uuid4()
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=turn_id,
        agent_input={"messages": []},
        context=_prepared_pdf_chat_context(project_id=uuid4()),
        canonical_base=CanonicalRunBase.initial(),
    )

    context = _agent_context_with_correlation(
        prepared=prepared,
        correlation=CorrelationSnapshot(
            request_id="req_agent_context",
            thread_id=thread_id,
            chat_message_id=message_id,
            chat_turn_id=turn_id,
        ),
    )

    assert context["project_id"] == str(prepared.context.project_id)
    assert context["correlationRequestId"] == "req_agent_context"
    assert context["correlationThreadId"] == str(thread_id)
    assert context["correlationChatMessageId"] == str(message_id)
    assert context["correlationChatTurnId"] == str(turn_id)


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
def test_agent_context_with_correlation_rejects_incomplete_correlation(
    correlation: CorrelationSnapshot,
    field_label: str,
) -> None:
    prepared = PreparedChatRun(
        thread_id=uuid4(),
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_prepared_pdf_chat_context(project_id=uuid4()),
        canonical_base=CanonicalRunBase.initial(),
    )

    with pytest.raises(RuntimeError, match=field_label):
        _agent_context_with_correlation(
            prepared=prepared,
            correlation=correlation,
        )


async def test_chat_stream_timing_records_event_shape() -> None:
    class _FakeStreamTimingRecorder:
        def __init__(self) -> None:
            self.records: list[DiagnosticEvent] = []

        async def record(
            self,
            record: DiagnosticEvent,
        ) -> None:
            self.records.append(record)

    service = _FakeStreamTimingRecorder()
    correlation = CorrelationSnapshot(request_id="req_stream_timing")

    await record_chat_stream_timing(
        service=service,
        correlation=correlation,
        status="failed",
        duration_ms=3,
        error_type="ChatStreamError",
    )

    assert len(service.records) == 1
    record = service.records[0]
    assert record.event_name == "chat.stream"
    assert record.correlation == correlation
    assert record.status == "failed"
    assert record.level == "error"
    assert record.duration_ms == 3
    assert record.error_type == "ChatStreamError"
    assert not hasattr(record, "message")
    assert not hasattr(record, "error_message")


async def test_provider_retry_diagnostics_are_ordered_and_payload_free() -> None:
    class _FakeDiagnosticRecorder:
        def __init__(self) -> None:
            self.records: list[DiagnosticEvent] = []

        async def record(self, record: DiagnosticEvent) -> None:
            self.records.append(record)

    correlation = CorrelationSnapshot(
        request_id="req_provider_retry",
        thread_id=uuid4(),
        chat_message_id=uuid4(),
        chat_turn_id=uuid4(),
    )
    service = _FakeDiagnosticRecorder()
    recorder = ChatObservabilityRecorder(correlation=correlation)
    recorder._diagnostic_recorder = service  # type: ignore[assignment]

    await recorder.record_provider_retry_sequence(
        (
            ProviderRetryKind.TRANSIENT_SAME_ROUTE,
            ProviderRetryKind.PROTOCOL_CORRECTION,
        )
    )

    assert [event.event_name for event in service.records] == [
        CHAT_PROVIDER_RETRY_EVENT_TYPE,
        CHAT_PROVIDER_RETRY_EVENT_TYPE,
    ]
    assert [event.status for event in service.records] == [
        "transient_same_route",
        "protocol_correction",
    ]
    assert all(event.correlation == correlation for event in service.records)
    assert all(event.level == "warning" for event in service.records)
    assert all(event.error_type is None for event in service.records)
    assert all(not hasattr(event, "message") for event in service.records)
    assert all(not hasattr(event, "payload") for event in service.records)


async def test_chat_llm_observability_sink_failure_does_not_raise() -> None:
    class BrokenUsageRecorder:
        async def record(self, record) -> None:
            del record
            raise RuntimeError("metrics unavailable")

    recorder = ChatObservabilityRecorder(
        correlation=CorrelationSnapshot(),
    )
    recorder._usage_recorder = BrokenUsageRecorder()  # type: ignore[assignment]

    await recorder.record_model_success(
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


@pytest.mark.parametrize(
    "accounting_failure",
    ("construction", "recording", "logging"),
)
async def test_provider_success_survives_accounting_and_fallback_sink_failures(
    accounting_failure: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    middleware = RecordPdfChatModelCallMiddleware()
    request = ModelRequest(
        model=_UsageChatModel(),
        messages=[],
        runtime=Runtime(context=_pdf_chat_model_call_context(project_id=str(uuid4()))),
    )
    message = AIMessage(
        content="Provider response.",
        response_metadata=(
            {"response_cost": "invalid"} if accounting_failure == "construction" else {}
        ),
        usage_metadata=(
            {
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
            }
            if accounting_failure == "logging"
            else None
        ),
    )
    expected = ModelResponse(result=[message])

    async def handle(actual: ModelRequest) -> ModelResponse:
        assert actual is request
        return expected

    if accounting_failure == "recording":

        async def fail_recording(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("accounting recorder unavailable")

        monkeypatch.setattr(
            chat_observability_module.NormalizedLlmUsageRecorder,
            "record",
            fail_recording,
        )
    elif accounting_failure == "logging":

        def fail_logging(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("accounting logging unavailable")

        monkeypatch.setattr(llm_usage_module.logger, "info", fail_logging)

    with ExitStack() as sinks:
        sinks.enter_context(
            _throwing_message_log_sink(
                chat_observability_module.logger,
                "Failed to record chat LLM usage accounting.",
            )
        )
        if accounting_failure == "logging":
            sinks.enter_context(
                _throwing_message_log_sink(
                    llm_usage_module.logger,
                    "Failed to emit normalized LLM usage telemetry.",
                )
            )
        response = await middleware.awrap_model_call(request, handle)

    assert response is expected


@pytest.mark.parametrize(
    "response_metadata",
    (
        {
            "token_usage": {
                "input_tokens": 4,
                "output_tokens": 3,
                "total_tokens": 2,
            }
        },
        {
            "token_usage": {
                "input_tokens": "invalid",
                "output_tokens": 3,
                "total_tokens": 3,
            }
        },
        {"response_cost": -0.5},
        {"response_cost": "invalid"},
    ),
)
async def test_chat_middleware_returns_provider_success_when_accounting_is_invalid(
    caplog: pytest.LogCaptureFixture,
    response_metadata: dict[str, object],
) -> None:
    middleware = RecordPdfChatModelCallMiddleware()
    request = ModelRequest(
        model=_UsageChatModel(),
        messages=[],
        runtime=Runtime(context=_pdf_chat_model_call_context(project_id=str(uuid4()))),
    )
    message = AIMessage(
        content="Provider response.",
        response_metadata=response_metadata,
    )
    expected = ModelResponse(result=[message])

    async def handle(actual: ModelRequest) -> ModelResponse:
        assert actual is request
        return expected

    caplog.set_level(logging.WARNING, logger="app.chat.observability")

    response = await middleware.awrap_model_call(request, handle)

    assert response is expected
    warnings = [
        record
        for record in caplog.records
        if record.message == "Failed to record chat LLM usage accounting."
    ]
    assert len(warnings) == 1
    assert warnings[0].exc_info is None


async def test_chat_failure_accounting_does_not_replace_provider_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _ProviderError(Exception):
        pass

    class _BrokenAccountingModel(_UsageChatModel):
        @property
        def custom_llm_provider(self) -> str:
            raise RuntimeError("provider metadata failed")

    middleware = RecordPdfChatModelCallMiddleware()
    request = ModelRequest(
        model=_BrokenAccountingModel(),
        messages=[],
        runtime=Runtime(context=_pdf_chat_model_call_context(project_id=str(uuid4()))),
    )

    async def handle(actual: ModelRequest) -> ModelResponse:
        assert actual is request
        raise _ProviderError("provider failed")

    caplog.set_level(logging.WARNING, logger="app.chat.observability")

    with pytest.raises(_ProviderError, match="provider failed"):
        await middleware.awrap_model_call(request, handle)

    assert "Failed to record chat LLM usage accounting." not in caplog.text


async def test_chat_accounting_does_not_swallow_cancellation() -> None:
    class _CancelledUsageRecorder:
        async def record(self, record) -> None:
            del record
            raise asyncio.CancelledError

    recorder = ChatObservabilityRecorder(
        correlation=CorrelationSnapshot(),
    )
    recorder._usage_recorder = _CancelledUsageRecorder()  # type: ignore[assignment]

    with pytest.raises(asyncio.CancelledError):
        await recorder.record_model_success(
            response=ModelResponse(result=[AIMessage(content="Provider response.")]),
            llm_call_id="llm_cancelled_accounting",
            duration_ms=1,
        )


async def test_chat_middleware_records_model_cancellation_distinctly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readings = iter((10.0, 10.019))
    monkeypatch.setattr(pdf_chat_module, "perf_counter", readings.__next__)
    middleware = RecordPdfChatModelCallMiddleware()
    request = ModelRequest(
        model=_UsageChatModel(),
        messages=[],
        runtime=Runtime(context=_pdf_chat_model_call_context(project_id=str(uuid4()))),
    )

    async def cancel(_request: ModelRequest) -> ModelResponse:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await middleware.awrap_model_call(request, cancel)

    record = llm_usage_records[-1]
    assert record.cancelled is True
    assert record.success is False
    assert record.outcome == "cancelled"
    assert record.error_type == "CancelledError"
    assert record.metrics.duration_ms == 19
    assert record.correlation.llm_call_id is not None
    assert record.correlation.llm_call_id.startswith("llm_")


@pytest.mark.parametrize(
    "accounting_failure_type",
    (RuntimeError, asyncio.CancelledError),
)
async def test_chat_cancellation_accounting_failure_preserves_original_cancellation(
    monkeypatch: pytest.MonkeyPatch,
    accounting_failure_type: type[BaseException],
) -> None:
    middleware = RecordPdfChatModelCallMiddleware()
    request = ModelRequest(
        model=_UsageChatModel(),
        messages=[],
        runtime=Runtime(context=_pdf_chat_model_call_context(project_id=str(uuid4()))),
    )
    expected = asyncio.CancelledError("model call cancelled")

    async def cancel(_request: ModelRequest) -> ModelResponse:
        raise expected

    async def fail_accounting(*_args: object, **_kwargs: object) -> None:
        raise accounting_failure_type("accounting unavailable")

    monkeypatch.setattr(
        ChatObservabilityRecorder,
        "record_model_cancellation",
        fail_accounting,
    )

    with pytest.raises(asyncio.CancelledError) as raised:
        await middleware.awrap_model_call(request, cancel)

    assert raised.value is expected
