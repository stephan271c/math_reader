from __future__ import annotations

import asyncio
import json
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
from app.chat.runs.execution import (
    RetainedChatRunExecution,
    RetainedChatRunOutcome,
)
from app.chat.runs.retained import (
    RetainedChatRunLimits,
    RetainedChatRunManager,
)
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
    ChatMessageUpdatePlan,
    EditReplacementPlan,
    UnansweredRegenerationReplacementPlan,
)
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.streaming.protocol import (
    ErrorChunk,
    FinishChunk,
    encode_ui_done,
    encode_ui_sse_chunk,
)
from app.chat.streaming.langchain_adapter import AGENT_RUNTIME_STEP_METADATA_KEY
from app.chat.streaming.response import stream_chat_run
from app.core.config import PipelineDiagnosticDetail
from app.observability.contracts import (
    CorrelationSnapshot,
    DiagnosticEvent,
)
from app.llm_registry.provenance import environment_model_execution_ref
from tests.app.observability.recording import (
    CapturedUsage,
    diagnostic_events,
    llm_usage_records,
)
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
    _install_test_pdf_chat_agent(app, model=_UsageStreamingChatModel())
    project = (
        await client.post("/api/v1/projects", json={"name": "Chat observability"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    configured_context = await client.patch(
        "/api/v1/llm/providers/openai/model-context/test-chat-model",
        json={"context_limit_tokens": 100_000},
    )
    assert configured_context.status_code == 200

    streamed = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json={
            "command": "submit",
            "text": "Track detached usage",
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
    history_response = await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    history_page = history_response.json()
    messages = history_page["messages"]
    assert [message["role"] for message in messages] == ["human", "ai"]
    UUID(messages[0]["id"])
    assistant = messages[1]
    context_snapshot = assistant["context_snapshot"]
    assert context_snapshot["used_tokens"] == 12
    assert context_snapshot["cached_input_tokens"] == 3
    assert context_snapshot["accounting_provenance"] == "authoritative"
    assert sum(context_snapshot["breakdown"].values()) == 12

    streamed_chunks = [
        json.loads(line.removeprefix("data: "))
        for line in streamed.text.splitlines()
        if line.startswith("data: {")
    ]
    terminal_context = next(
        chunk["messageMetadata"]["context_snapshot"]
        for chunk in streamed_chunks
        if chunk.get("type") == "message-metadata"
        and "context_snapshot" in chunk["messageMetadata"]
    )
    assert terminal_context == context_snapshot

    context_response = await client.get(
        f"/api/v1/chat/threads/{thread['id']}/context",
        params={
            "canonicalRevision": history_page["canonical_revision"],
            "providerSlug": "openai",
            "remoteModelId": "test-chat-model",
        },
    )
    assert context_response.status_code == 200
    # The context endpoint estimates the next request from canonical history and
    # current tools; terminal metadata retains the completed model call's usage.
    current_context = context_response.json()
    assert current_context["accounting_provenance"] == "estimated"
    assert current_context["cached_input_tokens"] is None
    assert current_context["canonical_revision"] == history_page["canonical_revision"]
    assert current_context["provider_slug"] == "openai"
    assert current_context["remote_model_id"] == "test-chat-model"
    assert current_context["context_limit_tokens"] == 100_000
    assert current_context["used_tokens"] == sum(current_context["breakdown"].values())

    async with session_factory() as session:
        assistant_row = await session.get(ChatMessage, UUID(assistant["id"]))
        assert assistant_row is not None
        assert assistant_row.turn_id is not None
        assert assistant_row.metadata_json is not None
        stored_context = assistant_row.metadata_json["context_snapshot"]
        assert stored_context["accounting_provenance"] == "authoritative"
        assert stored_context["used_tokens"] == 12
        assert stored_context["cached_input_tokens"] == 3
        turn_id = str(assistant_row.turn_id)
        usage_events = [CapturedUsage(record) for record in llm_usage_records]
        timing_events = [
            event for event in diagnostic_events if event.event_name == "chat.stream"
        ]

    assert len(usage_events) == 1
    usage_event = usage_events[0]
    assert usage_event.request_id == "req_chat_usage"
    assert str(usage_event.project_id) == project["id"]
    assert str(usage_event.thread_id) == thread["id"]
    assert str(usage_event.chat_message_id) == assistant["id"]
    assert str(usage_event.chat_turn_id) == turn_id
    assert usage_event.llm_call_id is not None
    assert usage_event.operation == "pdf_chat"
    assert not hasattr(usage_event, "provider")
    assert usage_event.success is True
    assert usage_event.input_tokens == 10
    assert usage_event.cached_input_tokens == 3
    assert usage_event.output_tokens == 4
    assert usage_event.reasoning_tokens == 2
    assert usage_event.total_tokens == 14
    assert len(timing_events) == 1
    timing_event = timing_events[0]
    assert str(timing_event.correlation.chat_message_id) == assistant["id"]
    assert str(timing_event.correlation.chat_turn_id) == turn_id
    assert str(timing_event.correlation.project_id) == project["id"]
    assert timing_event.correlation.request_id == "req_chat_usage"
    assert str(timing_event.correlation.thread_id) == thread["id"]
    assert timing_event.status == "completed"
    assert timing_event.level == "info"
    assert not hasattr(timing_event, "error_message")
    assert timing_event.duration_ms is not None


@pytest.mark.parametrize("diagnostic_detail", tuple(PipelineDiagnosticDetail))
async def test_retained_chat_usage_and_stream_observability_are_independent(
    client,
    app,
    diagnostic_detail: PipelineDiagnosticDetail,
) -> None:
    app.state.settings.pipeline_diagnostic_detail = diagnostic_detail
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
            "command": "submit",
            "text": "Check independent logging",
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
    assert len(llm_usage_records) == 1
    assert (
        len([event for event in diagnostic_events if event.event_name == "chat.stream"])
        == 1
    )


async def test_pipeline_detail_off_preserves_failed_stream_diagnostic(
    client,
    app,
    session_factory,
    caplog,
) -> None:
    app.state.settings.pipeline_diagnostic_detail = PipelineDiagnosticDetail.OFF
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
                "command": "submit",
                "text": "Fail this run",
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
        and '"event":"chat.stream"' in record.message
    ]
    assert len(logs) == 1
    async with session_factory() as session:
        timings = [
            event for event in diagnostic_events if event.event_name == "chat.stream"
        ]
        messages = (
            await session.scalars(
                select(ChatMessage).where(ChatMessage.thread_id == UUID(thread["id"]))
            )
        ).all()
    assert len(timings) == 1
    assert timings[0].status == "failed"
    assert timings[0].error_type == "RuntimeError"
    assert [message.role.value for message in messages] == ["human"]


async def test_model_repr_in_failure_observability_does_not_expose_credential() -> None:
    credential = "observability-model-credential-sentinel"
    model = ProviderRetryChatLiteLLM(
        model="openai/observability-model",
        api_key=credential,
        custom_llm_provider="openai",
    )
    model.client = SimpleNamespace()
    model._create_message_dicts([HumanMessage(content="test")], stop=None)
    recorder = ChatObservabilityRecorder(
        correlation=CorrelationSnapshot(request_id="repr-safe-model-failure"),
    )

    await recorder.record_model_failure(
        llm_call_id="llm_repr_safe_failure",
        duration_ms=1,
        exc=RuntimeError(f"Provider failed for {model!r}"),
    )

    event = CapturedUsage(llm_usage_records[-1])
    assert event.success is False
    assert event.error_type == "RuntimeError"
    assert not hasattr(event, "error_message")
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


class _InterleavedTextReasoningStream(_CompletedAgentStream):
    def __init__(self) -> None:
        super().__init__()
        self._chunks = iter(
            (
                _message_stream_part("final answer"),
                {
                    "type": "messages",
                    "data": (
                        AIMessage(
                            content=[
                                {
                                    "type": "reasoning",
                                    "reasoning": "late reasoning",
                                }
                            ]
                        ),
                        {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
                    ),
                },
                _message_stream_part("continued answer"),
            )
        )

    async def __anext__(self) -> dict:
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration from None


class _InternalSystemMessageStream(_CompletedAgentStream):
    def __init__(self) -> None:
        super().__init__()
        self._yielded = False

    async def __anext__(self) -> dict:
        if self._yielded:
            raise StopAsyncIteration
        self._yielded = True
        return {
            "type": "messages",
            "data": (
                SystemMessage(content="private generated context"),
                {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
            ),
        }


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
        agent_input: PdfTurnAgentInput | None,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> _CompletedAgentStream:
        del config, context, stream_mode, version
        self.agent_input = agent_input
        return self.stream


class _ReplacementAnchorGuardAgent(_ManagedAgent):
    def context_anchor_for_checkpoint(self, **_kwargs: object) -> object:
        raise AssertionError("structural replacement must reconstruct its context")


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
    persisted_arguments: dict[str, Any] | None = None

    async def persist_assistant(**kwargs: Any) -> None:
        nonlocal persisted, persisted_arguments
        persisted += 1
        persisted_arguments = kwargs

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
    assert persisted_arguments is not None
    assert recorder.attempts == 1
    assert recorder.records[0].status == "completed"
    assert execution.delivery_terminal is not None
    assert execution.delivery_terminal.outcome is RetainedChatRunOutcome.COMPLETED


@pytest.mark.parametrize("replacement_kind", ["edit", "answered", "unanswered"])
async def test_structural_replacement_never_seeds_a_provider_anchor(
    monkeypatch: pytest.MonkeyPatch,
    replacement_kind: str,
) -> None:
    human_message_id = uuid4()
    turn_id = uuid4()
    if replacement_kind == "edit":
        replacement_plan = EditReplacementPlan(
            human_message_id=human_message_id,
            turn_id=turn_id,
            delete_message_ids=(uuid4(),),
            human_message_update=ChatMessageUpdatePlan(
                content="edited question",
                selections=(),
            ),
        )
    elif replacement_kind == "answered":
        replacement_plan = AnsweredRegenerationReplacementPlan(
            human_message_id=human_message_id,
            turn_id=turn_id,
            expected_assistant_message_id=uuid4(),
        )
    else:
        replacement_plan = UnansweredRegenerationReplacementPlan(
            human_message_id=human_message_id,
            turn_id=turn_id,
        )
    prior_checkpoint = CanonicalCheckpointRef(
        checkpoint_id="prior-checkpoint",
        turn_id=uuid4(),
        producer_assistant_run_id=uuid4(),
    )
    prepared = PreparedChatRun(
        thread_id=uuid4(),
        human_message_id=human_message_id,
        turn_id=turn_id,
        agent_input={"messages": []},
        context=_prepared_pdf_chat_context(
            project_id=uuid4(),
            agent_runtime_override=AgentRuntimeOverride(
                execution_ref=environment_model_execution_ref(
                    provider="test",
                    model="replacement-model",
                    adapter_family="test",
                )
            ),
        ),
        canonical_base=CanonicalRunBase.checkpoint(prior_checkpoint),
        replacement_plan=replacement_plan,
    )

    async def persist_assistant(**_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(response_module, "persist_assistant_message", persist_assistant)
    chunks = [
        chunk
        async for chunk in stream_chat_run(
            agent=_ReplacementAnchorGuardAgent(_CompletedAgentStream()),
            diagnostic_recorder=_TimingRecorder(),
            request_id=f"req-anchor-{replacement_kind}",
            prepared=prepared,
            checkpoint_history=_CheckpointHistoryRecorder(),
            execution=RetainedChatRunExecution(),
        )
    ]

    assert chunks[-1] == FinishChunk(finishReason="stop")


class _TimingRecorder:
    def __init__(self) -> None:
        self.attempts = 0
        self.records: list[DiagnosticEvent] = []

    async def record(
        self,
        record: DiagnosticEvent,
        *,
        exception: BaseException | None = None,
    ) -> None:
        self.attempts += 1
        self.records.append(record)
        if exception is not None:
            assert record.error_type == type(exception).__name__


class _FailingTimingRecorder(_TimingRecorder):
    async def record(
        self,
        record: DiagnosticEvent,
        *,
        exception: BaseException | None = None,
    ) -> None:
        del record, exception
        self.attempts += 1
        raise RuntimeError("observability unavailable")


class _BlockedTimingRecorder(_TimingRecorder):
    async def record(
        self,
        record: DiagnosticEvent,
        *,
        exception: BaseException | None = None,
    ) -> None:
        del record, exception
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
    assert recorded_system is not prepared_system
    assert recorded_human is not prepared_human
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


async def test_stream_chat_run_resumes_native_input_checkpoint_with_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = PreparedChatRun(
        thread_id=uuid4(),
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": [HumanMessage(content="already checkpointed")]},
        context=_prepared_pdf_chat_context(project_id=uuid4()),
        canonical_base=CanonicalRunBase.clean_root(),
        input_checkpoint_id="native-input-checkpoint",
    )
    agent = _RecordingAgent(_CompletedAgentStream())
    persisted: dict[str, Any] = {}

    async def persist_assistant(**kwargs: Any) -> None:
        persisted.update(kwargs)

    monkeypatch.setattr(response_module, "persist_assistant_message", persist_assistant)
    _ = [
        chunk
        async for chunk in stream_chat_run(
            agent=agent,
            diagnostic_recorder=_TimingRecorder(),
            request_id="req-native-input-resume",
            prepared=prepared,
            checkpoint_history=_CheckpointHistoryRecorder(),
            execution=RetainedChatRunExecution(),
        )
    ]

    assert agent.agent_input is None
    assert persisted["input_checkpoint_id"] == "native-input-checkpoint"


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

    assert observed[-4:] == [
        "text-end",
        "durable-commit",
        "data-statement-mention-annotations",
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
    assert not hasattr(timing, "error_message")


@pytest.mark.parametrize(
    ("stream", "expected_stage"),
    (
        (_ProviderFailedCloseCancelledStream(), "agent_iteration"),
        (_InternalSystemMessageStream(), "agent_chunk_mapping"),
    ),
)
async def test_provider_iteration_and_chunk_mapping_have_stable_identity(
    stream: _CompletedAgentStream,
    expected_stage: str,
) -> None:
    recorder = _TimingRecorder()
    execution = RetainedChatRunExecution()
    response = stream_chat_run(
        agent=_ManagedAgent(stream),
        diagnostic_recorder=recorder,
        request_id="req-failure-stage",
        prepared=_managed_prepared(),
        checkpoint_history=_CheckpointHistoryRecorder(),
        execution=execution,
    )

    with pytest.raises(RuntimeError):
        _ = [chunk async for chunk in response]

    assert recorder.attempts == 1
    [event] = recorder.records
    assert event.failure_stage == expected_stage
    assert event.failure_code == "unexpected_exception"
    assert event.error_type == "RuntimeError"
    assert execution.failure is not None
    assert execution.failure.failure_stage == expected_stage
    assert execution.failure.failure_code == "unexpected_exception"


async def test_interleaved_text_and_reasoning_stream_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _TimingRecorder()

    streamed_bytes, _ = await _run_managed_timing_case(
        stream=_InterleavedTextReasoningStream(),
        recorder=recorder,
        monkeypatch=monkeypatch,
    )

    _assert_completed_terminal_delivery(streamed_bytes)
    _assert_one_timing(
        recorder,
        status="completed",
        error_type=None,
    )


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


async def test_stop_during_cleanup_logs_provider_failure_safely(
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
        if record.getMessage().startswith("Retained chat lifecycle failed.")
    )
    assert retained_failure.exc_info is not None
    assert "Traceback" in response_caplog.text
    assert "diagnostic sentinel" not in retained_failure.getMessage()
    assert "failure_stage=agent_iteration" in retained_failure.getMessage()
    assert "failure_code=unexpected_exception" in retained_failure.getMessage()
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


async def test_agent_close_logging_omits_provider_failure_payload(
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
    assert "Traceback" not in response_caplog.text
    for sentinel in sentinels:
        assert sentinel not in response_caplog.text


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
