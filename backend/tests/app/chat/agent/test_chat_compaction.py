from __future__ import annotations

import asyncio
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from langchain.agents.middleware import (
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

import app.chat.agent.compaction as compaction_module
from app.chat.agent.compaction import (
    DynamicPdfChatCompactionMiddleware,
    PdfChatCompactionError,
    PdfChatCompactionLimitError,
    PdfChatCompactionResponseError,
    is_compaction_memory,
)
from app.chat.context.snapshot import ChatContextRunAccumulator
from app.chat.context.types import PdfChatModelCallContext
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.llm_registry.contracts import ApiKeySecret
from app.llm_registry.provenance import environment_model_execution_ref
from app.llm_registry.task_routing import ResolvedLlmRoute


class _SummaryModel(BaseChatModel):
    summaries: list[AIMessage]
    calls: list[list[BaseMessage]]
    failures: list[BaseException]

    def __init__(
        self,
        *,
        summaries: Sequence[AIMessage] = (AIMessage(content="compact memory"),),
        failures: Sequence[BaseException] = (),
    ) -> None:
        super().__init__(
            summaries=list(summaries),
            failures=list(failures),
            calls=[],
        )

    @property
    def _llm_type(self) -> str:
        return "compaction-test-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        self.calls.append(list(messages))
        if self.failures:
            raise self.failures.pop(0)
        return ChatResult(generations=[ChatGeneration(message=self.summaries.pop(0))])


class _BlockingSummaryModel(BaseChatModel):
    _started: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    _release: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)

    @property
    def _llm_type(self) -> str:
        return "blocking-compaction-test-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        raise AssertionError("blocking summary model requires async execution")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        self._started.set()
        await self._release.wait()
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="late"))]
        )


def _route(*, threshold: int, limit: int = 1_000_000) -> ResolvedLlmRoute:
    return ResolvedLlmRoute(
        provider_slug="test",
        adapter_family="test",
        remote_model_id="same-model",
        base_url="https://example.test/v1",
        api_key_secret=ApiKeySecret("secret"),
        context_limit_tokens=limit,
        effective_compaction_threshold_tokens=threshold,
        compaction_threshold_source="override",
    )


def _request(
    *,
    messages: list[BaseMessage],
    model: BaseChatModel,
    threshold: int,
    limit: int = 1_000_000,
    tools: Sequence[object] = (),
) -> tuple[ModelRequest[PdfChatModelCallContext | None], ChatContextRunAccumulator]:
    route = _route(threshold=threshold, limit=limit)
    execution_ref = environment_model_execution_ref(
        provider="test",
        model="same-model",
        adapter_family="test",
    )
    accumulator = ChatContextRunAccumulator(token_counter=lambda value: len(value))
    context: PdfChatModelCallContext = {
        "project_id": str(uuid4()),
        "currentPdf": {},
        "agentRuntimeOverride": AgentRuntimeOverride(
            resolved_route=route,
            execution_ref=execution_ref,
        ),
        "correlationRequestId": "req-compaction",
        "correlationThreadId": str(uuid4()),
        "correlationChatMessageId": str(uuid4()),
        "correlationChatTurnId": str(uuid4()),
        "runModel": model,
        "runModelExecutionRef": execution_ref,
        "contextAccumulator": accumulator,
    }
    runtime = SimpleNamespace(context=context)
    return (
        ModelRequest(
            model=model,
            messages=messages,
            tools=list(tools),
            state={"messages": messages},
            runtime=runtime,
        ),
        accumulator,
    )


def _long_history() -> list[BaseMessage]:
    return [
        SystemMessage(content="base PDF/tool/citation instructions"),
        HumanMessage(content="old question " + "q" * 500, id=str(uuid4())),
        AIMessage(content="old answer " + "a" * 500, id=str(uuid4())),
        HumanMessage(content="another old question " + "r" * 500, id=str(uuid4())),
        AIMessage(
            content="",
            id=str(uuid4()),
            tool_calls=[{"name": "read", "args": {"page": 2}, "id": "call-1"}],
        ),
        ToolMessage(
            content="tool result " + "t" * 500,
            tool_call_id="call-1",
            id=str(uuid4()),
        ),
        SystemMessage(content="current generated PDF context"),
        HumanMessage(content="current request", id=str(uuid4())),
    ]


async def _answer_handler(
    captured: list[ModelRequest[PdfChatModelCallContext | None]],
    request: ModelRequest[PdfChatModelCallContext | None],
) -> ModelResponse[Any]:
    captured.append(request)
    return ModelResponse(result=[AIMessage(content="answer", id=str(uuid4()))])


async def test_threshold_equality_compacts_before_answer_and_preserves_required_tail() -> (
    None
):
    model = _SummaryModel()
    messages = _long_history()
    request, accumulator = _request(
        messages=messages,
        model=model,
        threshold=10_000_000,
    )
    before = accumulator.estimate_request_tokens(request)
    request.runtime.context["agentRuntimeOverride"] = AgentRuntimeOverride(
        resolved_route=_route(threshold=before),
        execution_ref=request.runtime.context["runModelExecutionRef"],
    )
    captured: list[ModelRequest[PdfChatModelCallContext | None]] = []

    result = await DynamicPdfChatCompactionMiddleware().awrap_model_call(
        request,
        lambda value: _answer_handler(captured, value),
    )

    assert isinstance(result, ExtendedModelResponse)
    assert len(model.calls) == 1
    compacted = captured[0].messages
    assert compacted[0] is messages[0]
    assert sum(is_compaction_memory(message) for message in compacted) == 1
    assert messages[-2:] == compacted[-2:]
    tool_call_index = next(
        index
        for index, message in enumerate(compacted)
        if isinstance(message, AIMessage) and message.tool_calls
    )
    assert isinstance(compacted[tool_call_index + 1], ToolMessage)
    assert accumulator.last_compaction is not None
    assert accumulator.last_compaction.status == "succeeded"
    assert accumulator.last_compaction.before_tokens == before
    assert accumulator.last_compaction.after_tokens is not None
    assert accumulator.last_compaction.after_tokens < before


async def test_large_tool_result_triggers_next_round_compaction_and_tools_are_counted() -> (
    None
):
    model = _SummaryModel()
    messages = _long_history()
    request, accumulator = _request(
        messages=messages,
        model=model,
        threshold=10_000_000,
        tools=[{"name": "large_schema", "description": "s" * 1_000}],
    )
    with_tools = accumulator.estimate_request_tokens(request)
    without_tools, _ = _request(
        messages=messages,
        model=model,
        threshold=1,
    )
    request.runtime.context["agentRuntimeOverride"] = AgentRuntimeOverride(
        resolved_route=_route(threshold=with_tools),
        execution_ref=request.runtime.context["runModelExecutionRef"],
    )
    captured: list[ModelRequest[PdfChatModelCallContext | None]] = []

    result = await DynamicPdfChatCompactionMiddleware().awrap_model_call(
        request,
        lambda value: _answer_handler(captured, value),
    )

    assert isinstance(result, ExtendedModelResponse)
    assert with_tools > accumulator.estimate_request_tokens(without_tools)
    assert any(
        isinstance(message, ToolMessage) and "t" * 100 in str(message.content)
        for message in captured[0].messages
    )


async def test_repeated_compaction_replaces_prior_memory() -> None:
    model = _SummaryModel(summaries=[AIMessage(content="new memory")])
    previous_memory = SystemMessage(
        content="old memory",
        additional_kwargs={"lc_source": "pdf_chat_compaction_memory_v1"},
    )
    messages = [
        SystemMessage(content="base"),
        previous_memory,
        HumanMessage(content="old" + "x" * 500),
        AIMessage(content="old answer" + "y" * 500),
        HumanMessage(content="current"),
    ]
    request, accumulator = _request(
        messages=messages, model=model, threshold=10_000_000
    )
    before = accumulator.estimate_request_tokens(request)
    request.runtime.context["agentRuntimeOverride"] = AgentRuntimeOverride(
        resolved_route=_route(threshold=before),
        execution_ref=request.runtime.context["runModelExecutionRef"],
    )
    captured: list[ModelRequest[PdfChatModelCallContext | None]] = []

    result = await DynamicPdfChatCompactionMiddleware().awrap_model_call(
        request,
        lambda value: _answer_handler(captured, value),
    )

    assert isinstance(result, ExtendedModelResponse)
    memories = [
        message for message in captured[0].messages if is_compaction_memory(message)
    ]
    assert len(memories) == 1
    assert "new memory" in memories[0].text
    assert "old memory" not in memories[0].text


@pytest.mark.parametrize(
    "summary",
    [
        AIMessage(content=""),
        AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "1"}]),
    ],
)
async def test_invalid_summary_leaves_history_unchanged(summary: AIMessage) -> None:
    model = _SummaryModel(summaries=[summary])
    messages = _long_history()
    request, accumulator = _request(
        messages=messages, model=model, threshold=10_000_000
    )
    before = accumulator.estimate_request_tokens(request)
    request.runtime.context["agentRuntimeOverride"] = AgentRuntimeOverride(
        resolved_route=_route(threshold=before),
        execution_ref=request.runtime.context["runModelExecutionRef"],
    )
    captured: list[ModelRequest[PdfChatModelCallContext | None]] = []

    with pytest.raises(PdfChatCompactionResponseError):
        await DynamicPdfChatCompactionMiddleware().awrap_model_call(
            request,
            lambda value: _answer_handler(captured, value),
        )

    assert captured == []
    assert request.state["messages"] is messages
    assert accumulator.last_compaction is not None
    assert accumulator.last_compaction.status == "failed"


async def test_summary_overflow_retries_once_with_bounded_trim() -> None:
    model = _SummaryModel(
        summaries=[AIMessage(content="trimmed summary")],
        failures=[ValueError("maximum context length exceeded")],
    )
    messages = _long_history()
    messages[1:1] = [
        HumanMessage(content="much older one" + "m" * 200),
        AIMessage(content="much older answer" + "n" * 200),
        HumanMessage(content="much older two" + "o" * 200),
        AIMessage(content="much older answer" + "p" * 200),
    ]
    request, accumulator = _request(
        messages=messages, model=model, threshold=10_000_000
    )
    before = accumulator.estimate_request_tokens(request)
    request.runtime.context["agentRuntimeOverride"] = AgentRuntimeOverride(
        resolved_route=_route(threshold=before),
        execution_ref=request.runtime.context["runModelExecutionRef"],
    )
    captured: list[ModelRequest[PdfChatModelCallContext | None]] = []

    result = await DynamicPdfChatCompactionMiddleware().awrap_model_call(
        request,
        lambda value: _answer_handler(captured, value),
    )

    assert isinstance(result, ExtendedModelResponse)
    assert len(model.calls) == 2
    assert "Earlier compactable history omitted" in model.calls[1][-1].text


async def test_required_context_over_threshold_returns_typed_failure() -> None:
    model = _SummaryModel(summaries=[AIMessage(content="z" * 1_000)])
    request, accumulator = _request(
        messages=_long_history(),
        model=model,
        threshold=10,
        limit=20,
    )

    with pytest.raises(PdfChatCompactionLimitError):
        await DynamicPdfChatCompactionMiddleware().awrap_model_call(
            request,
            lambda value: _answer_handler([], value),
        )

    assert accumulator.last_compaction is not None
    assert accumulator.last_compaction.status == "failed"


async def test_provider_failure_leaves_history_unchanged() -> None:
    model = _SummaryModel(failures=[RuntimeError("provider unavailable")])
    messages = _long_history()
    request, accumulator = _request(
        messages=messages, model=model, threshold=10_000_000
    )
    before = accumulator.estimate_request_tokens(request)
    request.runtime.context["agentRuntimeOverride"] = AgentRuntimeOverride(
        resolved_route=_route(threshold=before),
        execution_ref=request.runtime.context["runModelExecutionRef"],
    )

    with pytest.raises(PdfChatCompactionError, match="could not summarize"):
        await DynamicPdfChatCompactionMiddleware().awrap_model_call(
            request,
            lambda value: _answer_handler([], value),
        )

    assert request.state["messages"] is messages
    assert accumulator.last_compaction is not None
    assert accumulator.last_compaction.status == "failed"


async def test_timeout_leaves_history_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(compaction_module, "COMPACTION_SUMMARY_TIMEOUT_SECONDS", 0.001)
    model = _BlockingSummaryModel()
    messages = _long_history()
    request, accumulator = _request(
        messages=messages, model=model, threshold=10_000_000
    )
    before = accumulator.estimate_request_tokens(request)
    request.runtime.context["agentRuntimeOverride"] = AgentRuntimeOverride(
        resolved_route=_route(threshold=before),
        execution_ref=request.runtime.context["runModelExecutionRef"],
    )

    with pytest.raises(PdfChatCompactionError, match="timed out"):
        await DynamicPdfChatCompactionMiddleware().awrap_model_call(
            request,
            lambda value: _answer_handler([], value),
        )

    assert request.state["messages"] is messages
    assert accumulator.last_compaction is not None
    assert accumulator.last_compaction.status == "failed"


async def test_cancellation_leaves_history_unchanged() -> None:
    model = _BlockingSummaryModel()
    messages = _long_history()
    request, accumulator = _request(
        messages=messages, model=model, threshold=10_000_000
    )
    before = accumulator.estimate_request_tokens(request)
    request.runtime.context["agentRuntimeOverride"] = AgentRuntimeOverride(
        resolved_route=_route(threshold=before),
        execution_ref=request.runtime.context["runModelExecutionRef"],
    )
    task = asyncio.create_task(
        DynamicPdfChatCompactionMiddleware().awrap_model_call(
            request,
            lambda value: _answer_handler([], value),
        )
    )
    await model._started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert request.state["messages"] is messages
    assert accumulator.last_compaction is not None
    assert accumulator.last_compaction.status == "failed"
