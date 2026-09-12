"""Delegated model calls must not replace parent or sibling context accounting."""

import asyncio
from dataclasses import replace
from typing import Any
from uuid import uuid4
from deepagents.backends import StateBackend, FilesystemBackend

from langchain.agents.middleware import (
    AgentMiddleware,
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.runtime import Runtime
from pydantic import PrivateAttr

from app.chat.agent.compaction import DynamicPdfChatCompactionMiddleware
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.pdf_chat import (
    RecordPdfChatModelCallMiddleware,
    SelectPdfChatModelMiddleware,
)
from app.chat.context.types import PdfChatModelCallContext
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.core.config import get_settings
from app.llm_registry.contracts import ApiKeySecret
from app.llm_registry.model_context import ResolvedModelContext
from app.llm_registry.provenance import (
    environment_model_execution_ref,
    model_execution_ref_from_route,
)
from app.llm_registry.task_routing import ResolvedLlmRoute
from doc_processing.llm_io.protocol_correction import (
    ProtocolMismatch,
    ProviderProtocolMismatchError,
)
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)


def _context(model: ScriptedToolChatModel, *, threshold: int = 100_000):
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    execution_ref = environment_model_execution_ref(
        provider="test", model="same-model", adapter_family="test"
    )
    context.update(
        runModel=model,
        runModelExecutionRef=execution_ref,
        agentRuntimeOverride=AgentRuntimeOverride(
            resolved_route=ResolvedLlmRoute(
                provider_slug="test",
                adapter_family="test",
                remote_model_id="same-model",
                base_url="https://example.test/v1",
                api_key_secret=ApiKeySecret("unused"),
                model_context=ResolvedModelContext(1_000_000, threshold, "override"),
            ),
            execution_ref=execution_ref,
        ),
    )
    return context


async def test_concurrent_child_calls_preserve_parent_and_matching_usage_anchors():
    model = ScriptedToolChatModel(responses=[])
    context = _context(model)
    parent = context["contextAccumulator"]
    parent_request = ModelRequest(
        model=model, messages=[HumanMessage("parent")], runtime=Runtime(context=context)
    )
    parent.record_request(parent_request)
    parent.record_response(
        ModelResponse(
            result=[
                AIMessage(
                    "parent plans",
                    usage_metadata={
                        "input_tokens": 900,
                        "output_tokens": 100,
                        "total_tokens": 1000,
                    },
                )
            ]
        )
    )
    parent_anchor = parent.export_provider_anchor()
    selector = SelectPdfChatModelMiddleware()
    compactor = DynamicPdfChatCompactionMiddleware(
        backend=StateBackend(), is_subagent=True
    )
    recorder = RecordPdfChatModelCallMiddleware()
    barrier = asyncio.Barrier(2)
    requests: list[ModelRequest[PdfChatModelCallContext | None]] = []

    async def provider(request):
        requests.append(request)
        await barrier.wait()
        return ModelResponse(
            result=[
                AIMessage(
                    f"Answer for {request.messages[-1].content}",
                    usage_metadata={
                        "input_tokens": 700,
                        "output_tokens": 100,
                        "total_tokens": 800,
                    },
                )
            ]
        )

    async def record(request):
        response = await recorder.awrap_model_call(request, provider)
        accumulator = request.runtime.context["contextAccumulator"]
        continuation = request.override(messages=[*request.messages, *response.result])
        assert accumulator.estimate_request_tokens(continuation) == 800
        return response

    async def compact(request):
        return await compactor.awrap_model_call(request, record)

    responses = await asyncio.gather(
        *(
            selector.awrap_model_call(
                parent_request.override(messages=[HumanMessage(child)]), compact
            )
            for child in ("first child", "second child")
        )
    )
    assert [response.result[0].content for response in responses] == [
        "Answer for first child",
        "Answer for second child",
    ]
    assert (
        len({id(request.runtime.context["contextAccumulator"]) for request in requests})
        == 2
    )
    assert parent.export_provider_anchor() == parent_anchor


class _ConcurrentSummaryModel(ScriptedToolChatModel):
    _both_started: asyncio.Barrier = PrivateAttr(
        default_factory=lambda: asyncio.Barrier(2)
    )

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        await self._both_started.wait()
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage("compact memory"))]
        )


async def test_concurrent_child_compactions_have_independent_active_attempts(tmp_path):
    model = _ConcurrentSummaryModel(responses=[])
    context = _context(model, threshold=12_000)
    parent = context["contextAccumulator"]
    history = [
        SystemMessage("base instructions"),
        HumanMessage("old question " + "q" * 500, id=str(uuid4())),
        AIMessage("old answer " + "a" * 60_000, id=str(uuid4())),
        HumanMessage("current request", id=str(uuid4())),
    ]
    request = ModelRequest(
        model=model,
        messages=history,
        state={"messages": history},
        runtime=Runtime(context=context),
    )
    selector = SelectPdfChatModelMiddleware()
    compactor = DynamicPdfChatCompactionMiddleware(
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        is_subagent=True,
    )
    recorder = RecordPdfChatModelCallMiddleware()
    child_accumulators = []

    async def provider(request):
        child_accumulators.append(request.runtime.context["contextAccumulator"])
        return ModelResponse(result=[AIMessage("answer")])

    async def record(request):
        return await recorder.awrap_model_call(request, provider)

    async def compact(request):
        response = await compactor.awrap_model_call(request, record)
        assert isinstance(response, ExtendedModelResponse)
        # LangChain's middleware composition carries the command separately
        # and gives outer middleware the contained model response.
        return response.model_response

    calls = [
        asyncio.create_task(selector.awrap_model_call(request, compact))
        for _ in range(2)
    ]
    try:
        responses = await asyncio.gather(*calls)
    finally:
        for call in calls:
            call.cancel()
        await asyncio.gather(*calls, return_exceptions=True)

    assert [response.result[0].content for response in responses] == [
        "answer",
        "answer",
    ]
    assert len({id(accumulator) for accumulator in child_accumulators}) == 2
    assert all(
        accumulator.last_compaction is not None for accumulator in child_accumulators
    )
    assert parent.last_compaction is None
    assert not parent.has_basis


async def test_production_graph_keeps_delegated_usage_out_of_parent_anchor(monkeypatch):
    async def allow_tools(tools, **kwargs):
        return list(tools)

    monkeypatch.setattr(
        "app.chat.agent.external_source_authorization.authorized_model_tools",
        allow_tools,
    )
    model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "description": "research",
                            "subagent_type": "general-purpose",
                        },
                        "id": "delegate",
                    }
                ],
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 10,
                    "total_tokens": 20,
                },
            ),
            AIMessage(
                "Research complete.",
                usage_metadata={
                    "input_tokens": 400,
                    "output_tokens": 100,
                    "total_tokens": 500,
                },
            ),
            AIMessage(
                "Done.",
                usage_metadata={
                    "input_tokens": 20,
                    "output_tokens": 10,
                    "total_tokens": 30,
                },
            ),
        ]
    )
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    parent = context["contextAccumulator"]
    observed = []

    class ObserveContextMiddleware(AgentMiddleware):
        async def awrap_model_call(self, request, handler):
            response = await handler(request)
            observed.append(
                (
                    response.result[0].usage_metadata["total_tokens"],
                    parent.provider_anchor_tokens,
                )
            )
            return response

    agent = create_test_pdf_chat_agent(
        model=model,
        checkpointer=create_memory_checkpointer(),
        middleware=[ObserveContextMiddleware()],
    )
    result = await agent.ainvoke(
        {"messages": [HumanMessage("Delegate research")]},
        {"configurable": {"thread_id": str(uuid4())}},
        context=context,
    )
    assert result["messages"][-1].content == "Done."
    assert observed == [(20, 20), (500, 20), (30, 30)]


async def test_child_accounting_isolation_preserves_protocol_correction_between_rounds(
    monkeypatch,
):
    initial_model = ScriptedToolChatModel(responses=[])
    corrected_model = ScriptedToolChatModel(responses=[])
    context = _context(initial_model)
    route = replace(
        context["agentRuntimeOverride"].resolved_route,
        provider_slug="openai",
        adapter_family="openai_compatible",
        api_protocol="chat_completions",
    )
    execution_ref = model_execution_ref_from_route(route)
    context["agentRuntimeOverride"] = AgentRuntimeOverride(
        resolved_route=route, execution_ref=execution_ref
    )
    context["runModelExecutionRef"] = execution_ref
    parent = context["contextAccumulator"]
    selected_protocols = []

    def correct_model(*, route, **kwargs):
        selected_protocols.append(route.api_protocol)
        return corrected_model

    monkeypatch.setattr("app.chat.agent.pdf_chat.create_chat_model", correct_model)
    selector = SelectPdfChatModelMiddleware(settings=get_settings())
    compactor = DynamicPdfChatCompactionMiddleware(
        backend=StateBackend(), is_subagent=True
    )
    recorder = RecordPdfChatModelCallMiddleware()
    downstream_protocols = []

    async def provider(request):
        downstream_protocols.append(
            request.runtime.context["runModelExecutionRef"].api_protocol
        )
        if request.model is initial_model:
            raise ProviderProtocolMismatchError(
                ProtocolMismatch("chat_completions", "responses"),
                provider_error=RuntimeError("provider requires responses"),
            )
        assert request.model is corrected_model
        return ModelResponse(result=[AIMessage("corrected answer")])

    async def record(request):
        return await recorder.awrap_model_call(request, provider)

    async def compact(request):
        return await compactor.awrap_model_call(request, record)

    request = ModelRequest(
        model=initial_model,
        messages=[HumanMessage("child question")],
        runtime=Runtime(context=context),
    )
    first_response = await selector.awrap_model_call(request, compact)
    next_response = await selector.awrap_model_call(request, compact)
    assert first_response.result[0].content == "corrected answer"
    assert next_response.result[0].content == "corrected answer"
    assert selected_protocols == ["responses"]
    assert downstream_protocols == ["chat_completions", "responses", "responses"]
    assert context["runModel"] is corrected_model
    assert not parent.has_basis
