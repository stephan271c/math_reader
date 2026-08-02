from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Iterator
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from sqlalchemy import select

import app.chat.streaming.response as response_module
from app.chat.context.assistant_metadata import (
    AssistantStatementMentionAnnotationsPart,
)
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.checkpoints import CanonicalCheckpointRef
from app.chat.agent.chat_model import ProviderRetryChatLiteLLM
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.observability import ChatObservabilityRecorder
from app.chat.models import ChatMessage
from app.chat.runs.retained import (
    RetainedChatRunExecution,
    RetainedChatRunLimits,
    RetainedChatRunManager,
    RetainedChatRunOutcome,
)
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.streaming.protocol import (
    ErrorChunk,
    FinishChunk,
    encode_ui_done,
    encode_ui_sse_chunk,
)
from app.chat.streaming.response import stream_chat_run
from app.core.config import PipelineDiagnosticDetail, Settings
from app.observability.contracts import (
    CorrelationSnapshot,
    DiagnosticEvent,
)
from app.observability.models import LlmUsageEvent, ObservabilityEvent
from tests.app.chat_agent_helpers import _prepared_pdf_chat_context
from tests.app.chat_streaming_helpers import (
    _FailingAgent,
    _create_chat_thread,
    _install_test_pdf_chat_agent,
    _message_stream_part,
)
from tests.app.observability.logging_helpers import capture_app_logger


RAW_PROVIDER_USAGE = {
    "prompt_tokens": 10,
    "completion_tokens": 4,
    "total_tokens": 14,
    "prompt_tokens_details": {"cached_tokens": 3},
    "completion_tokens_details": {"reasoning_tokens": 2},
}


def _assert_credential_not_rendered(value: object, credential: str) -> None:
    for rendered in (repr(value), str(value)):
        if credential in rendered:
            raise AssertionError("Credential appeared in an observability value.")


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
    app.state.settings.diagnostic_event_persistence_enabled = True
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
    assert len(timing_events) == 1
    timing_event = timing_events[0]
    assert timing_event.correlation_json == {
        "chat_message_id": assistant["id"],
        "chat_turn_id": turn_id,
        "project_id": project["id"],
        "request_id": "req_chat_usage",
        "thread_id": thread["id"],
    }
    assert timing_event.status == "completed"
    assert timing_event.level == "info"
    assert timing_event.payload_json == {}
    assert timing_event.error_message is None
    assert timing_event.duration_ms is not None


@pytest.mark.parametrize(
    (
        "diagnostic_detail",
        "usage_enabled",
        "persistence_enabled",
        "usage_count",
        "timing_count",
    ),
    (
        (PipelineDiagnosticDetail.OFF, True, True, 1, 1),
        (PipelineDiagnosticDetail.VERBOSE, False, True, 0, 1),
        (PipelineDiagnosticDetail.STANDARD, True, False, 1, 0),
    ),
)
async def test_retained_chat_usage_and_stream_observability_are_independent(
    client,
    app,
    session_factory,
    diagnostic_detail: PipelineDiagnosticDetail,
    usage_enabled: bool,
    persistence_enabled: bool,
    usage_count: int,
    timing_count: int,
) -> None:
    app.state.settings.pipeline_diagnostic_detail = diagnostic_detail
    app.state.settings.diagnostic_event_persistence_enabled = persistence_enabled
    app.state.settings.llm_usage_logging_enabled = usage_enabled
    _install_test_pdf_chat_agent(app, model=_UsageStreamingChatModel())
    project = (
        await client.post(
            "/api/v1/projects",
            json={"name": f"Chat observability {diagnostic_detail}"},
        )
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    streamed = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json={
            "id": thread["id"],
            "trigger": "submit-message",
            "message": {
                "id": str(uuid4()),
                "role": "user",
                "parts": [{"type": "text", "text": "Check independent logging"}],
            },
            "selections": [],
            "workspaceState": {
                "openDocumentIds": [],
                "activeDocumentId": None,
                "pageByDocumentId": {},
            },
        },
        headers={"X-Request-ID": "req_chat_independent_observability"},
    )

    assert streamed.status_code == 200
    async with session_factory() as session:
        usage_events = (await session.scalars(select(LlmUsageEvent))).all()
        timing_events = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.event_type == "chat.stream"
                )
            )
        ).all()
    assert len(usage_events) == usage_count
    assert len(timing_events) == timing_count


@pytest.mark.parametrize("persistence_enabled", (False, True))
async def test_pipeline_detail_off_preserves_failed_stream_diagnostic(
    client,
    app,
    session_factory,
    caplog,
    persistence_enabled: bool,
) -> None:
    app.state.settings.pipeline_diagnostic_detail = PipelineDiagnosticDetail.OFF
    app.state.settings.diagnostic_event_persistence_enabled = persistence_enabled
    project = (
        await client.post(
            "/api/v1/projects",
            json={"name": "Failed chat diagnostic with pipeline detail off"},
        )
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    app.state.pdf_chat_agent = _FailingAgent("provider failed")

    with capture_app_logger(caplog, logging.ERROR, "app.observability.diagnostics"):
        streamed = await client.post(
            f"/api/v1/chat/threads/{thread['id']}/stream",
            json={
                "id": thread["id"],
                "trigger": "submit-message",
                "message": {
                    "id": str(uuid4()),
                    "role": "user",
                    "parts": [{"type": "text", "text": "Fail this run"}],
                },
                "selections": [],
                "workspaceState": {
                    "openDocumentIds": [],
                    "activeDocumentId": None,
                    "pageByDocumentId": {},
                },
            },
            headers={"X-Request-ID": "req_chat_failed_diagnostic_off"},
        )

    assert streamed.status_code == 200
    assert '"type":"error"' in streamed.text
    logs = [
        record
        for record in caplog.records
        if record.name == "app.observability.diagnostics"
        and "PDF chat stream delivery failed" in record.message
    ]
    assert len(logs) == 1
    async with session_factory() as session:
        timings = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.event_type == "chat.stream"
                )
            )
        ).all()
        messages = (
            await session.scalars(
                select(ChatMessage).where(ChatMessage.thread_id == UUID(thread["id"]))
            )
        ).all()
    assert len(timings) == int(persistence_enabled)
    if timings:
        assert timings[0].status == "failed"
        assert timings[0].error_type == "RuntimeError"
    assert [message.role.value for message in messages] == ["human"]


async def test_model_repr_in_failure_observability_does_not_expose_credential(
    session_factory,
) -> None:
    credential = "observability-model-credential-sentinel"
    model = ProviderRetryChatLiteLLM(
        model="openai/observability-model",
        api_key=credential,
        custom_llm_provider="openai",
    )
    model.client = SimpleNamespace()
    model._create_message_dicts([HumanMessage(content="test")], stop=None)
    recorder = ChatObservabilityRecorder(
        session_factory,
        Settings(_env_file=None),
        correlation=CorrelationSnapshot(request_id="repr-safe-model-failure"),
    )

    await recorder.record_model_failure(
        model=model,
        llm_call_id="llm_repr_safe_failure",
        duration_ms=1,
        exc=RuntimeError(f"Provider failed for {model!r}"),
    )

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(LlmUsageEvent).where(
                    LlmUsageEvent.request_id == "repr-safe-model-failure"
                )
            )
        ).one()
    assert event.success is False
    assert event.error_type == "RuntimeError"
    assert event.error_message is None
    _assert_credential_not_rendered(vars(event), credential)


class _CompletedAgentStream:
    def __init__(self, text: str = "complete response") -> None:
        self._text = text
        self._yielded = False
        self.close_calls = 0

    def __aiter__(self) -> _CompletedAgentStream:
        return self

    async def __anext__(self) -> dict:
        if self._yielded:
            raise StopAsyncIteration
        self._yielded = True
        return _message_stream_part(self._text)

    async def aclose(self) -> None:
        self.close_calls += 1


class _CloseCancelledAgentStream(_CompletedAgentStream):
    async def aclose(self) -> None:
        self.close_calls += 1
        raise asyncio.CancelledError


class _CloseFailedAgentStream(_CompletedAgentStream):
    async def aclose(self) -> None:
        self.close_calls += 1
        raise RuntimeError("private provider close failure")


class _CloseBlockedAgentStream(_CompletedAgentStream):
    def __init__(self) -> None:
        super().__init__()
        self.close_started = asyncio.Event()

    async def aclose(self) -> None:
        self.close_calls += 1
        self.close_started.set()
        await asyncio.Event().wait()


class _ProviderFailedCloseCancelledStream(_CloseCancelledAgentStream):
    async def __anext__(self) -> dict:
        raise RuntimeError("private provider response failure")


class _ProviderFailedBlockedCloseStream(_CompletedAgentStream):
    def __init__(self) -> None:
        super().__init__()
        self.close_started = asyncio.Event()

    async def __anext__(self) -> dict:
        raise RuntimeError("diagnostic sentinel")

    async def aclose(self) -> None:
        self.close_calls += 1
        self.close_started.set()
        await asyncio.Event().wait()


class _BlockingAgentStream(_CompletedAgentStream):
    def __init__(self) -> None:
        super().__init__()
        self.iteration_started = asyncio.Event()

    async def __anext__(self) -> dict:
        self.iteration_started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class _ManagedAgent:
    def __init__(self, stream: _CompletedAgentStream) -> None:
        self.stream = stream

    def astream(self, *_args: object, **_kwargs: object) -> _CompletedAgentStream:
        return self.stream


class _RecordingAgent:
    def __init__(self, stream: _CompletedAgentStream) -> None:
        self.stream = stream
        self.agent_input: PdfTurnAgentInput | None = None

    def astream(
        self,
        agent_input: PdfTurnAgentInput,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> _CompletedAgentStream:
        del config, context, stream_mode, version
        self.agent_input = agent_input
        return self.stream


class _CheckpointHistoryRecorder:
    async def canonical_ref_for_completed_assistant(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        assistant_run_id: UUID,
    ) -> CanonicalCheckpointRef:
        del thread_id
        return CanonicalCheckpointRef(
            checkpoint_id="checkpoint-after-assistant",
            turn_id=turn_id,
            producer_assistant_run_id=assistant_run_id,
        )


async def test_stream_timing_is_attempted_without_affecting_settlement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    persisted = 0

    async def persist_assistant(**_kwargs: Any) -> None:
        nonlocal persisted
        persisted += 1

    monkeypatch.setattr(response_module, "persist_assistant_message", persist_assistant)
    execution = RetainedChatRunExecution()
    recorder = _TimingRecorder()
    chunks = [
        chunk
        async for chunk in stream_chat_run(
            agent=_ManagedAgent(_CompletedAgentStream()),
            diagnostic_recorder=recorder,
            request_id="req-stream-timing",
            prepared=_managed_prepared(),
            checkpoint_history=_CheckpointHistoryRecorder(),
            execution=execution,
        )
    ]

    assert chunks[-1] == FinishChunk(finishReason="stop")
    assert persisted == 1
    assert recorder.attempts == 1
    assert recorder.records[0].status == "completed"
    assert execution.delivery_terminal is not None
    assert execution.delivery_terminal.outcome is RetainedChatRunOutcome.COMPLETED


class _TimingRecorder:
    def __init__(self) -> None:
        self.attempts = 0
        self.records: list[DiagnosticEvent] = []

    async def record(
        self,
        record: DiagnosticEvent,
    ) -> None:
        self.attempts += 1
        self.records.append(record)


class _FailingTimingRecorder(_TimingRecorder):
    async def record(
        self,
        record: DiagnosticEvent,
    ) -> None:
        del record
        self.attempts += 1
        raise RuntimeError("observability unavailable")


class _BlockedTimingRecorder(_TimingRecorder):
    async def record(
        self,
        record: DiagnosticEvent,
    ) -> None:
        del record
        self.attempts += 1
        await asyncio.Event().wait()


async def test_stream_chat_run_hands_agent_detached_typed_prepared_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system_message = SystemMessage(
        content=[{"type": "text", "text": "System original"}],
        additional_kwargs={"system": {"flags": ["original"]}},
        id="system-1",
        response_metadata={"usage": {"input_tokens": 1}},
        custom_extension={"labels": ["system"]},
    )
    human_message = HumanMessage(
        content=[{"type": "text", "text": "Human original"}],
        additional_kwargs={"human": {"flags": ["original"]}},
        id="human-1",
        response_metadata={"usage": {"input_tokens": 2}},
        custom_extension={"labels": ["human"]},
    )
    caller_messages = [system_message, human_message]
    prepared = PreparedChatRun(
        thread_id=uuid4(),
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": caller_messages},
        context=_prepared_pdf_chat_context(project_id=uuid4()),
        canonical_base=CanonicalRunBase.initial(),
    )
    prepared_system, prepared_human = prepared.agent_input["messages"]
    agent = _RecordingAgent(_CompletedAgentStream())

    async def persist_assistant(**_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(response_module, "persist_assistant_message", persist_assistant)
    stream = stream_chat_run(
        agent=agent,
        diagnostic_recorder=_TimingRecorder(),
        request_id="req-prepared-message-handoff",
        prepared=prepared,
        checkpoint_history=_CheckpointHistoryRecorder(),
        execution=RetainedChatRunExecution(),
    )

    caller_messages.reverse()
    system_message.content[0]["text"] = "Caller system mutation"
    system_message.additional_kwargs["system"]["flags"].append("caller")
    system_message.response_metadata["usage"]["input_tokens"] = 99
    getattr(system_message, "custom_extension")["labels"].append("caller")
    human_message.content[0]["text"] = "Caller human mutation"
    human_message.additional_kwargs["human"]["flags"].append("caller")
    human_message.response_metadata["usage"]["input_tokens"] = 99
    getattr(human_message, "custom_extension")["labels"].append("caller")

    _ = [chunk async for chunk in stream]

    recorded_input = agent.agent_input
    assert recorded_input is not None
    assert list(recorded_input) == ["messages"]
    recorded_messages = recorded_input["messages"]
    assert type(recorded_messages) is list
    assert [type(message) for message in recorded_messages] == [
        SystemMessage,
        HumanMessage,
    ]
    recorded_system, recorded_human = recorded_messages
    assert recorded_system is not system_message
    assert recorded_human is not human_message
    assert recorded_system is prepared_system
    assert recorded_human is prepared_human
    assert recorded_system.content == [{"type": "text", "text": "System original"}]
    assert recorded_human.content == [{"type": "text", "text": "Human original"}]
    assert recorded_system.additional_kwargs == {"system": {"flags": ["original"]}}
    assert recorded_human.additional_kwargs == {"human": {"flags": ["original"]}}
    assert recorded_system.id == "system-1"
    assert recorded_human.id == "human-1"
    assert recorded_system.response_metadata == {"usage": {"input_tokens": 1}}
    assert recorded_human.response_metadata == {"usage": {"input_tokens": 2}}
    assert getattr(recorded_system, "custom_extension") == {"labels": ["system"]}
    assert getattr(recorded_human, "custom_extension") == {"labels": ["human"]}


async def test_stream_emits_durable_application_annotations_before_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = PreparedChatRun(
        thread_id=uuid4(),
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_prepared_pdf_chat_context(
            project_id=uuid4(),
            current_pdf=CurrentPdfContext(document_id=str(uuid4())),
        ),
        canonical_base=CanonicalRunBase.initial(),
    )
    annotation_part = AssistantStatementMentionAnnotationsPart.model_validate(
        {
            "type": "data-statement-mention-annotations",
            "data": {"occurrences": []},
        }
    )
    observed: list[str] = []

    async def persist_assistant(**_kwargs: Any):
        observed.append("durable-commit")
        return annotation_part

    monkeypatch.setattr(response_module, "persist_assistant_message", persist_assistant)
    stream = stream_chat_run(
        agent=_RecordingAgent(_CompletedAgentStream("No mention.")),
        diagnostic_recorder=_TimingRecorder(),
        request_id="req-annotation-order",
        prepared=prepared,
        checkpoint_history=_CheckpointHistoryRecorder(),
        execution=RetainedChatRunExecution(),
    )

    async for chunk in stream:
        observed.append(chunk.type)

    assert observed[-5:] == [
        "text-end",
        "durable-commit",
        "data-statement-mention-annotations",
        "message-metadata",
        "finish",
    ]


@pytest.fixture
def response_caplog(
    caplog: pytest.LogCaptureFixture,
) -> Iterator[pytest.LogCaptureFixture]:
    app_logger = logging.getLogger("app")
    app_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="app.chat.streaming.response")
    caplog.set_level(logging.WARNING, logger="app.chat.runs.retained")
    try:
        yield caplog
    finally:
        app_logger.removeHandler(caplog.handler)


def _managed_prepared() -> PreparedChatRun:
    return PreparedChatRun(
        thread_id=uuid4(),
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_prepared_pdf_chat_context(project_id=uuid4()),
        canonical_base=CanonicalRunBase.initial(),
    )


async def _run_managed_timing_case(
    *,
    stream: _CompletedAgentStream,
    recorder: _TimingRecorder,
    monkeypatch: pytest.MonkeyPatch,
    limits: RetainedChatRunLimits | None = None,
    stop_before_completion: bool = False,
    stop_during_close: bool = False,
) -> tuple[bytes, RetainedChatRunOutcome | None]:
    prepared = _managed_prepared()

    class _PreparationAuthority:
        async def prepare_stream(self, *, thread_id, prepare):
            assert thread_id == prepared.thread_id
            return await prepare(None)

    async def persist_assistant(**_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(response_module, "persist_assistant_message", persist_assistant)
    monkeypatch.setattr(
        response_module,
        "AGENT_STREAM_CLOSE_TIMEOUT_SECONDS",
        10 if stop_during_close else 0.01,
    )
    monkeypatch.setattr(
        response_module,
        "DIAGNOSTIC_SETTLEMENT_TIMEOUT_SECONDS",
        0.01,
    )
    manager = RetainedChatRunManager(_PreparationAuthority(), limits=limits)

    async def prepare(_session) -> PreparedChatRun:
        return prepared

    def produce(
        run: PreparedChatRun,
        execution: RetainedChatRunExecution,
    ):
        return stream_chat_run(
            agent=_ManagedAgent(stream),
            diagnostic_recorder=recorder,
            request_id="req-managed-timing",
            prepared=run,
            checkpoint_history=_CheckpointHistoryRecorder(),
            execution=execution,
        )

    admitted = await manager.start(
        thread_id=prepared.thread_id,
        project_id=prepared.context.project_id,
        request_id="req-managed-timing",
        prepare=prepare,
        stream_factory=produce,
    )
    drain_task: asyncio.Task[bytes] | None = None
    try:
        if stop_before_completion or stop_during_close:
            drain_task = asyncio.create_task(
                _drain_reader(admitted.reader),
                name="managed-timing-reader",
            )
            if stop_before_completion:
                assert isinstance(stream, _BlockingAgentStream)
                await stream.iteration_started.wait()
            else:
                assert isinstance(stream, _ProviderFailedBlockedCloseStream)
                await stream.close_started.wait()
            outcome = await manager.cancel_active(
                thread_id=prepared.thread_id,
            )
            streamed_bytes = await drain_task
        else:
            streamed_bytes = await _drain_reader(admitted.reader)
            outcome = None
        return streamed_bytes, outcome
    finally:
        if drain_task is not None and not drain_task.done():
            drain_task.cancel()
            await asyncio.gather(drain_task, return_exceptions=True)
        await manager.shutdown()


async def _drain_reader(reader) -> bytes:
    return b"".join([chunk async for chunk in reader])


def _assert_failed_terminal_delivery(streamed_bytes: bytes) -> None:
    terminal = (
        encode_ui_sse_chunk(ErrorChunk(errorText="The assistant response failed."))
        + encode_ui_done()
    ).encode()
    assert streamed_bytes.endswith(terminal)


def _assert_completed_terminal_delivery(streamed_bytes: bytes) -> None:
    terminal = (
        encode_ui_sse_chunk(FinishChunk(finishReason="stop")) + encode_ui_done()
    ).encode()
    assert streamed_bytes.endswith(terminal)


def _assert_one_timing(
    recorder: _TimingRecorder,
    *,
    status: str,
    error_type: str | None,
) -> None:
    assert recorder.attempts == 1
    assert len(recorder.records) == 1
    timing = recorder.records[0]
    assert timing.correlation.request_id == "req-managed-timing"
    assert timing.status == status
    assert timing.error_type == error_type
    assert timing.error_message is None


async def test_retained_buffer_failure_survives_nested_close_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure_contract = (
        encode_ui_sse_chunk(ErrorChunk(errorText="The assistant response failed."))
        + encode_ui_done()
    ).encode()
    recorder = _TimingRecorder()
    stream = _CloseCancelledAgentStream("provider response " * 200)

    streamed_bytes, _ = await _run_managed_timing_case(
        stream=stream,
        recorder=recorder,
        monkeypatch=monkeypatch,
        limits=RetainedChatRunLimits(
            max_stream_bytes=len(failure_contract) + 1_000,
        ),
    )

    _assert_failed_terminal_delivery(streamed_bytes)
    assert stream.close_calls == 1
    _assert_one_timing(
        recorder,
        status="failed",
        error_type="_RetainedBufferLimitError",
    )


async def test_provider_failure_survives_nested_close_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _TimingRecorder()
    stream = _ProviderFailedCloseCancelledStream()

    streamed_bytes, _ = await _run_managed_timing_case(
        stream=stream,
        recorder=recorder,
        monkeypatch=monkeypatch,
    )

    _assert_failed_terminal_delivery(streamed_bytes)
    assert stream.close_calls == 1
    _assert_one_timing(
        recorder,
        status="failed",
        error_type="RuntimeError",
    )


async def test_stop_during_cleanup_preserves_provider_failure_traceback(
    monkeypatch: pytest.MonkeyPatch,
    response_caplog: pytest.LogCaptureFixture,
) -> None:
    recorder = _TimingRecorder()
    stream = _ProviderFailedBlockedCloseStream()

    streamed_bytes, outcome = await _run_managed_timing_case(
        stream=stream,
        recorder=recorder,
        monkeypatch=monkeypatch,
        stop_during_close=True,
    )

    assert outcome is RetainedChatRunOutcome.FAILED
    _assert_failed_terminal_delivery(streamed_bytes)
    assert stream.close_calls == 1
    _assert_one_timing(
        recorder,
        status="failed",
        error_type="RuntimeError",
    )
    retained_failure = next(
        record
        for record in response_caplog.records
        if record.getMessage().startswith("Retained chat producer failed.")
    )
    assert retained_failure.exc_info is not None
    assert retained_failure.exc_info[0] is RuntimeError
    assert "diagnostic sentinel" in response_caplog.text
    assert "producer_request_id=req-managed-timing" in response_caplog.text


async def test_explicit_stop_before_commit_stays_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _TimingRecorder()
    stream = _BlockingAgentStream()

    _, outcome = await _run_managed_timing_case(
        stream=stream,
        recorder=recorder,
        monkeypatch=monkeypatch,
        stop_before_completion=True,
    )

    assert outcome is RetainedChatRunOutcome.CANCELLED
    assert stream.close_calls == 1
    _assert_one_timing(recorder, status="cancelled", error_type="CancelledError")


async def test_cleanup_cancellation_after_durable_commit_stays_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _TimingRecorder()
    stream = _CloseCancelledAgentStream()

    streamed_bytes, _ = await _run_managed_timing_case(
        stream=stream,
        recorder=recorder,
        monkeypatch=monkeypatch,
    )

    _assert_completed_terminal_delivery(streamed_bytes)
    assert stream.close_calls == 1
    _assert_one_timing(recorder, status="completed", error_type=None)


@pytest.mark.parametrize(
    "stream_type",
    (_CloseFailedAgentStream, _CloseBlockedAgentStream),
)
async def test_close_failure_or_timeout_preserves_completed_timing(
    stream_type: type[_CompletedAgentStream],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _TimingRecorder()
    stream = stream_type()

    streamed_bytes, _ = await _run_managed_timing_case(
        stream=stream,
        recorder=recorder,
        monkeypatch=monkeypatch,
    )

    _assert_completed_terminal_delivery(streamed_bytes)
    assert stream.close_calls == 1
    _assert_one_timing(recorder, status="completed", error_type=None)
    assert not [
        task
        for task in asyncio.all_tasks()
        if task is not asyncio.current_task()
        and ("retained-chat" in task.get_name() or "managed-timing" in task.get_name())
    ]


@pytest.mark.parametrize(
    "recorder_type", (_FailingTimingRecorder, _BlockedTimingRecorder)
)
async def test_observability_failure_or_timeout_cannot_block_settlement(
    recorder_type: type[_TimingRecorder],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = recorder_type()
    stream = _CompletedAgentStream()

    streamed_bytes, _ = await _run_managed_timing_case(
        stream=stream,
        recorder=recorder,
        monkeypatch=monkeypatch,
    )

    _assert_completed_terminal_delivery(streamed_bytes)
    assert stream.close_calls == 1
    assert recorder.attempts == 1
    assert recorder.records == []


async def test_agent_close_logging_includes_traceback_context(
    response_caplog: pytest.LogCaptureFixture,
) -> None:
    sentinels = (
        "prompt-secret-sentinel",
        "provider-response-sentinel",
        "tool-payload-sentinel",
        "arbitrary-message-sentinel",
    )

    class _SensitiveCloseFailure:
        async def aclose(self) -> None:
            raise RuntimeError(" | ".join(sentinels))

    await response_module._close_agent_stream_best_effort(_SensitiveCloseFailure())

    assert "Agent stream close failed." in response_caplog.text
    assert "Traceback" in response_caplog.text
    for sentinel in sentinels:
        assert sentinel in response_caplog.text


async def test_external_cancellation_during_agent_close_is_not_suppressed() -> None:
    close_started = asyncio.Event()

    class _ExternallyCancelledClose:
        async def aclose(self) -> None:
            close_started.set()
            await asyncio.Event().wait()

    close_task = asyncio.create_task(
        response_module._close_agent_stream_best_effort(_ExternallyCancelledClose())
    )
    await close_started.wait()
    close_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await close_task
