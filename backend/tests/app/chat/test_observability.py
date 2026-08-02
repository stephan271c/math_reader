from __future__ import annotations

import asyncio
import logging
from uuid import uuid4

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatResult
from langgraph.runtime import Runtime
from sqlalchemy import select

from app.chat.agent.pdf_chat import RecordPdfChatModelCallMiddleware
from app.chat.observability import ChatObservabilityRecorder, record_chat_stream_timing
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.streaming.response import _agent_context_with_correlation
from app.core.config import Settings
from app.observability.contracts import (
    CorrelationSnapshot,
    DiagnosticEvent,
)
from app.observability.models import LlmUsageEvent
from tests.app.chat_agent_helpers import (
    _pdf_chat_model_call_context,
    _prepared_pdf_chat_context,
)


class _UsageChatModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "usage-test-model"

    def _generate(self, *args, **kwargs) -> ChatResult:
        raise NotImplementedError

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        del tools, tool_choice, kwargs
        return self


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
    assert record.message == "PDF chat stream delivery failed."
    assert record.correlation == correlation
    assert record.status == "failed"
    assert record.level == "error"
    assert record.duration_ms == 3
    assert record.error_type == "ChatStreamError"
    assert record.error_message is None


async def test_chat_llm_usage_middleware_disabled_invokes_provider_directly(
    monkeypatch: pytest.MonkeyPatch,
    session_factory,
) -> None:
    def fail_optional_work(*_args, **_kwargs):
        raise AssertionError("Disabled usage logging performed optional work.")

    monkeypatch.setattr("app.chat.agent.pdf_chat.perf_counter", fail_optional_work)
    monkeypatch.setattr("app.chat.agent.pdf_chat.new_llm_call_id", fail_optional_work)
    monkeypatch.setattr(
        "app.chat.agent.pdf_chat.ChatObservabilityRecorder",
        fail_optional_work,
    )
    middleware = RecordPdfChatModelCallMiddleware(
        session_factory=session_factory,
        settings=Settings(_env_file=None, llm_usage_logging_enabled=False),
    )
    request = ModelRequest(
        model=_UsageChatModel(),
        messages=[],
        runtime=Runtime(context=None),
    )
    expected = ModelResponse(result=[AIMessage(content="Provider response.")])
    handled: list[ModelRequest] = []

    async def handle(actual: ModelRequest) -> ModelResponse:
        handled.append(actual)
        return expected

    response = await middleware.awrap_model_call(request, handle)

    assert response is expected
    assert handled == [request]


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
    session_factory,
    response_metadata: dict[str, object],
) -> None:
    middleware = RecordPdfChatModelCallMiddleware(
        session_factory=session_factory,
        settings=Settings(_env_file=None, llm_usage_logging_enabled=True),
    )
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
    assert warnings[0].exc_info is not None
    async with session_factory() as session:
        assert (await session.scalars(select(LlmUsageEvent))).all() == []


async def test_chat_failure_accounting_does_not_replace_provider_exception(
    caplog: pytest.LogCaptureFixture,
    session_factory,
) -> None:
    class _ProviderError(Exception):
        pass

    class _BrokenAccountingModel(_UsageChatModel):
        @property
        def custom_llm_provider(self) -> str:
            raise RuntimeError("provider metadata failed")

    middleware = RecordPdfChatModelCallMiddleware(
        session_factory=session_factory,
        settings=Settings(_env_file=None, llm_usage_logging_enabled=True),
    )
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

    assert (
        sum(
            record.message == "Failed to record chat LLM usage accounting."
            for record in caplog.records
        )
        == 1
    )


async def test_chat_accounting_does_not_swallow_cancellation() -> None:
    class _CancelledSessionFactory:
        def __call__(self):
            raise asyncio.CancelledError

    recorder = ChatObservabilityRecorder(
        _CancelledSessionFactory(),
        Settings(_env_file=None),
        correlation=CorrelationSnapshot(),
    )

    with pytest.raises(asyncio.CancelledError):
        await recorder.record_model_success(
            model=_UsageChatModel(),
            response=ModelResponse(result=[AIMessage(content="Provider response.")]),
            llm_call_id="llm_cancelled_accounting",
            duration_ms=1,
        )
