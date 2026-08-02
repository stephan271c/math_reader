from __future__ import annotations

from uuid import uuid4

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatResult
from langgraph.runtime import Runtime

from app.chat.agent.pdf_chat import RecordPdfChatModelCallMiddleware
from app.chat.observability import ChatObservabilityRecorder, record_chat_stream_timing
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.streaming.response import _agent_context_with_correlation
from app.core.config import Settings
from app.observability.contracts import (
    CorrelationSnapshot,
    DiagnosticEvent,
)
from tests.app.chat_agent_helpers import _prepared_pdf_chat_context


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
