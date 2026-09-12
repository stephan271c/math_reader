"""Build the app-owned LangGraph PDF chat agent.

This module owns the boundary between application turn/context contracts and
LangGraph's broader compiled graph API, including model selection, tool safety,
checkpointing, and model-call observability.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any, Literal, Protocol, cast
from uuid import UUID

from deepagents import create_deep_agent
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.agents.middleware import (
    AgentState,
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START
from langgraph.prebuilt import ToolNode
from langgraph.types import StateSnapshot
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.chat.agent.chat_model import create_chat_model
from app.chat.agent.artifact_middleware import ArtifactProvenanceMiddleware
from app.chat.agent.compaction import DynamicPdfChatCompactionMiddleware
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.agent.tool_call_safety import (
    ChatAgentMiddleware,
    build_tool_call_safety_middleware,
    canonicalize_pdf_chat_tool_calls,
)
from app.chat.agent.tool.registration import build_pdf_chat_tools
from app.chat.agent.project_files import build_project_backend
from app.chat.agent.provider_retry import (
    PROVIDER_RETRY_COUNT_METADATA_KEY,
    ProviderRetryKind,
    observe_provider_retries,
)
from app.chat.agent.external_source_authorization import (
    ExternalSourceToolAuthorizationMiddleware,
    authorized_model_tools,
)
from app.arxiv.research import ArxivResearchService
from app.chat.correlation import parse_optional_uuid_boundary
from app.chat.context.types import PdfChatModelCallContext
from app.chat.context.snapshot import (
    ChatContextProviderAnchor,
    ChatContextRunAccumulator,
)
from app.chat.observability import (
    ChatObservabilityRecorder,
    new_llm_call_id,
)
from app.observability.contracts import CorrelationSnapshot
from doc_processing.timing import duration_ms
from app.rag.embeddings import EmbeddingRuntime
from app.llm_registry.provenance import (
    ModelExecutionRef,
    annotate_model_response_message,
    environment_model_execution_ref,
    model_execution_ref_from_route,
)
from doc_processing.llm_io.protocol_correction import (
    ProviderProtocolMismatchError,
)
from app.chat.agent.model_history_lowering import lower_model_history
from app.external_sources.citations import ExternalSourceCitationRefAllocator


type PdfChatStreamMode = (
    Literal["values", "updates", "messages"] | Sequence[Literal["updates", "messages"]]
)
type PdfChatStreamVersion = Literal["v1", "v2"]

_LEGACY_PROVIDER_RETRY_KINDS_METADATA_KEY = "math_reader_provider_retry_kinds"


class PdfChatAgent(Protocol):
    """Application-facing chat graph contract requiring per-call PDF context."""

    def astream(
        self,
        input: PdfTurnAgentInput | None,
        config: RunnableConfig | None = None,
        *,
        context: PdfChatModelCallContext,
        stream_mode: PdfChatStreamMode | None = None,
        version: PdfChatStreamVersion = "v1",
    ) -> AsyncIterator[Any]: ...

    async def ainvoke(
        self,
        input: PdfTurnAgentInput | None,
        config: RunnableConfig | None = None,
        *,
        context: PdfChatModelCallContext,
        stream_mode: Literal["values"] = "values",
        version: PdfChatStreamVersion = "v1",
    ) -> Any: ...

    async def aget_state(
        self,
        config: RunnableConfig,
        *,
        subgraphs: bool = False,
    ) -> StateSnapshot: ...

    def aget_state_history(
        self,
        config: RunnableConfig,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[StateSnapshot]: ...

    async def aupdate_state(
        self,
        config: RunnableConfig,
        values: dict[str, Any] | None,
        as_node: str | None = None,
    ) -> RunnableConfig: ...

    async def aseed_turn_input(
        self,
        input: PdfTurnAgentInput,
        config: RunnableConfig,
    ) -> RunnableConfig: ...

    async def context_tools(self) -> Sequence[BaseTool]:
        """Return the exact currently authorized model-facing tool contracts."""
        ...

    def context_anchor_for_checkpoint(
        self,
        *,
        thread_id: UUID,
        checkpoint_id: str,
        execution_ref: ModelExecutionRef,
    ) -> ChatContextProviderAnchor | None: ...

    def store_context_anchor(
        self,
        *,
        thread_id: UUID,
        checkpoint_id: str,
        execution_ref: ModelExecutionRef,
        anchor: ChatContextProviderAnchor,
    ) -> None: ...


class PdfChatModelResolver(Protocol):
    """Resolve the concrete model owned by one admitted graph invocation."""

    @property
    def initial_model(self) -> BaseChatModel: ...

    def resolve(self, context: PdfChatModelCallContext) -> BaseChatModel: ...


_UNRESOLVED_MODEL_ERROR = (
    "PDF chat invariant violated: the admitted per-run model was not installed."
)


class _UnresolvedPdfChatModel(BaseChatModel):
    """Framework-required compile model that cannot answer a production call."""

    @property
    def _llm_type(self) -> str:
        return "unresolved-pdf-chat-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        raise RuntimeError(_UNRESOLVED_MODEL_ERROR)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        raise RuntimeError(_UNRESOLVED_MODEL_ERROR)

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> BaseChatModel:
        del tools, tool_choice, kwargs
        return self


@dataclass(frozen=True, slots=True)
class ContextPdfChatModelResolver:
    """Resolve production models from admitted per-turn context and settings."""

    settings: Settings

    @property
    def initial_model(self) -> BaseChatModel:
        return _UnresolvedPdfChatModel()

    def resolve(self, context: PdfChatModelCallContext) -> BaseChatModel:
        route = context["agentRuntimeOverride"].resolved_route
        if route is None:
            raise ValueError("Chat execution requires an admitted backend LLM route.")
        return create_chat_model(settings=self.settings, route=route)


@dataclass(frozen=True, slots=True)
class FixedPdfChatModelResolver:
    """Return one real model at the same boundary used by production routing."""

    model: BaseChatModel

    @property
    def initial_model(self) -> BaseChatModel:
        return self.model

    def resolve(self, context: PdfChatModelCallContext) -> BaseChatModel:
        del context
        return self.model


class _CompiledPdfChatGraph(Protocol):
    def astream(
        self,
        input: PdfTurnAgentInput | None,
        config: RunnableConfig | None = None,
        *,
        context: PdfChatModelCallContext | None = None,
        stream_mode: Any = None,
        version: Any = "v1",
        **kwargs: Any,
    ) -> AsyncIterator[Any]: ...

    async def ainvoke(
        self,
        input: PdfTurnAgentInput | None,
        config: RunnableConfig | None = None,
        *,
        context: PdfChatModelCallContext | None = None,
        stream_mode: Any = "values",
        version: Any = "v1",
        **kwargs: Any,
    ) -> Any: ...

    async def aget_state(
        self,
        config: RunnableConfig,
        *,
        subgraphs: bool = False,
    ) -> StateSnapshot: ...

    def aget_state_history(
        self,
        config: RunnableConfig,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[StateSnapshot]: ...

    async def aupdate_state(
        self,
        config: RunnableConfig,
        values: PdfTurnAgentInput | dict[str, Any] | None,
        as_node: str | None = None,
    ) -> RunnableConfig: ...


@dataclass(frozen=True, slots=True)
class _StoredContextAnchor:
    checkpoint_id: str
    anchor: ChatContextProviderAnchor


MAX_CONTEXT_ANCHORS = 16


class _PdfChatAgentAdapter:
    """Narrow LangGraph's permissive graph API to the app-owned protocol."""

    def __init__(
        self,
        compiled_graph: _CompiledPdfChatGraph,
        *,
        model_resolver: PdfChatModelResolver,
        registered_tools: Sequence[BaseTool],
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self._compiled_graph = compiled_graph
        self._model_resolver = model_resolver
        self._registered_tools = tuple(registered_tools)
        self._session_factory = session_factory
        self._context_anchors: OrderedDict[
            tuple[UUID, ModelExecutionRef], _StoredContextAnchor
        ] = OrderedDict()

    def astream(
        self,
        input: PdfTurnAgentInput | None,
        config: RunnableConfig | None = None,
        *,
        context: PdfChatModelCallContext,
        stream_mode: PdfChatStreamMode | None = None,
        version: PdfChatStreamVersion = "v1",
    ) -> AsyncIterator[Any]:
        return self._compiled_graph.astream(
            input,
            config=config,
            context=self._context_with_run_model(context),
            stream_mode=stream_mode,
            version=version,
        )

    async def ainvoke(
        self,
        input: PdfTurnAgentInput | None,
        config: RunnableConfig | None = None,
        *,
        context: PdfChatModelCallContext,
        stream_mode: Literal["values"] = "values",
        version: PdfChatStreamVersion = "v1",
    ) -> Any:
        return await self._compiled_graph.ainvoke(
            input,
            config=config,
            context=self._context_with_run_model(context),
            stream_mode=stream_mode,
            version=version,
        )

    async def aget_state(
        self,
        config: RunnableConfig,
        *,
        subgraphs: bool = False,
    ) -> StateSnapshot:
        return await self._compiled_graph.aget_state(config, subgraphs=subgraphs)

    def aget_state_history(
        self,
        config: RunnableConfig,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[StateSnapshot]:
        return self._compiled_graph.aget_state_history(
            config, filter=filter, before=before, limit=limit
        )

    async def aupdate_state(
        self,
        config: RunnableConfig,
        values: dict[str, Any] | None,
        as_node: str | None = None,
    ) -> RunnableConfig:
        return await self._compiled_graph.aupdate_state(config, values, as_node)

    async def aseed_turn_input(
        self,
        input: PdfTurnAgentInput,
        config: RunnableConfig,
    ) -> RunnableConfig:
        """Persist an exact graph input boundary without executing the model."""

        # Native state updates write deltas on their parent checkpoint. Give
        # each admitted input its own parent before writing messages, so edits
        # and retries from the same accepted state cannot mix sibling writes.
        staged = await self._compiled_graph.aupdate_state(config, None, as_node=START)
        staged_configurable = staged.get("configurable")
        assert staged_configurable is not None
        return await self._compiled_graph.aupdate_state(
            {**config, "configurable": staged_configurable},
            input,
            as_node=START,
        )

    async def context_tools(self) -> Sequence[BaseTool]:
        return await authorized_model_tools(
            self._registered_tools,
            session_factory=self._session_factory,
        )

    def context_anchor_for_checkpoint(
        self,
        *,
        thread_id: UUID,
        checkpoint_id: str,
        execution_ref: ModelExecutionRef,
    ) -> ChatContextProviderAnchor | None:
        key = (thread_id, execution_ref)
        stored = self._context_anchors.get(key)
        if stored is not None:
            self._context_anchors.move_to_end(key)
        if stored is None or stored.checkpoint_id != checkpoint_id:
            return None
        return stored.anchor

    def store_context_anchor(
        self,
        *,
        thread_id: UUID,
        checkpoint_id: str,
        execution_ref: ModelExecutionRef,
        anchor: ChatContextProviderAnchor,
    ) -> None:
        key = (thread_id, execution_ref)
        self._context_anchors[key] = _StoredContextAnchor(
            checkpoint_id=checkpoint_id,
            anchor=anchor,
        )
        self._context_anchors.move_to_end(key)
        while len(self._context_anchors) > MAX_CONTEXT_ANCHORS:
            self._context_anchors.popitem(last=False)

    def _context_with_run_model(
        self,
        context: PdfChatModelCallContext,
    ) -> PdfChatModelCallContext:
        admitted_context = _require_model_call_context(context)
        model = self._model_resolver.resolve(admitted_context)
        execution_ref = _execution_ref_for_run(admitted_context, model)
        accumulator = admitted_context.get("contextAccumulator")
        if not isinstance(accumulator, ChatContextRunAccumulator):
            accumulator = ChatContextRunAccumulator()
        accumulator.configure(
            reasoning_detail_required=(
                execution_ref.compatibility.preserve_thinking
                or execution_ref.compatibility.thinking_mode == "enabled"
                or execution_ref.compatibility.reasoning_effort is not None
            ),
        )
        return {
            **admitted_context,
            "runModel": model,
            "contextAccumulator": accumulator,
            "externalSourceCitationRefs": ExternalSourceCitationRefAllocator(),
            "runModelExecutionRef": execution_ref,
            "runProtocolCorrectionAttempted": False,
        }


def create_pdf_chat_agent(
    *,
    checkpointer: BaseCheckpointSaver,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    embedding_runtime: EmbeddingRuntime,
    arxiv_research_service: ArxivResearchService | None = None,
) -> PdfChatAgent:
    """Build the checkpointed, session-bound production PDF chat agent."""
    return _compile_pdf_chat_agent(
        model_resolver=ContextPdfChatModelResolver(settings),
        checkpointer=checkpointer,
        session_factory=session_factory,
        settings=settings,
        tools=build_pdf_chat_tools(
            session_factory=session_factory,
            settings=settings,
            embedding_runtime=embedding_runtime,
            arxiv_research_service=arxiv_research_service,
        ),
        middleware=(),
        arxiv_research_service=arxiv_research_service,
    )


def _compile_pdf_chat_agent(
    *,
    model_resolver: PdfChatModelResolver,
    checkpointer: BaseCheckpointSaver,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    tools: Sequence[BaseTool],
    middleware: Sequence[ChatAgentMiddleware],
    arxiv_research_service: ArxivResearchService | None = None,
) -> PdfChatAgent:
    """Compile a graph from explicit infrastructure and extension inputs."""
    extra_middleware = list(middleware)
    application_tools = list(tools)
    _registered_tool_names(
        tools=application_tools,
        middleware=extra_middleware,
    )
    backend = build_project_backend(
        session_factory=session_factory,
        settings=settings,
        arxiv_research_service=arxiv_research_service,
    )

    def application_middleware(*, is_subagent: bool) -> list[ChatAgentMiddleware]:
        return [
            FilesystemMiddleware(
                backend=backend,
                tools=["ls", "read_file", "write_file", "edit_file", "grep"],
                # Structured application results must reach stream/history
                # projection intact; routed app compaction owns their budget.
                tool_token_limit_before_evict=None,
            ),
            _RoutedSummarizationSlot(),
            SelectPdfChatModelMiddleware(settings=settings),
            *build_tool_call_safety_middleware(),
            ArtifactProvenanceMiddleware(),
            *extra_middleware,
            ExternalSourceToolAuthorizationMiddleware(session_factory=session_factory),
            DynamicPdfChatCompactionMiddleware(
                backend=backend, is_subagent=is_subagent
            ),
            RecordPdfChatModelCallMiddleware(),
        ]

    agent = create_deep_agent(
        model=model_resolver.initial_model,
        tools=application_tools,
        backend=backend,
        middleware=application_middleware(is_subagent=False),
        subagents=[
            {
                "name": "general-purpose",
                "description": "Research project sources and prepare Markdown artifacts.",
                "system_prompt": (
                    "Use project-scoped virtual files. /documents/ and /external/ "
                    "are source evidence and read-only. Save generated Markdown in "
                    "/notes/ using flat .md filenames. Other files are internal "
                    "working material. Preserve citation references from source tools."
                ),
                "tools": application_tools,
                "middleware": application_middleware(is_subagent=True),
            }
        ],
        context_schema=PdfChatModelCallContext,
        checkpointer=checkpointer,
        name="pdf_chat",
    )
    # LangGraph's compiled graph exposes optional context and broad kwargs.
    # Keep that shape here so internal callers use the app-owned contract.
    return _PdfChatAgentAdapter(
        cast(_CompiledPdfChatGraph, agent),
        model_resolver=model_resolver,
        registered_tools=tuple(
            cast(ToolNode, agent.get_graph().nodes["tools"].data).tools_by_name.values()
        ),
        session_factory=session_factory,
    )


class _RoutedSummarizationSlot(AgentMiddleware):
    """Reserve the summary slot; the native engine runs after model routing.

    Deep Agents replaces middleware by name. Its fixed-model summarizer must
    not run before SelectPdfChatModelMiddleware installs the admitted model.
    Keeping this slot empty lets the request-local native summarizer run
    after model routing and source authorization. The app's existing
    PatchToolCallsMiddleware likewise replaces the framework's matching slot.
    """

    @property
    def name(self) -> str:
        return "SummarizationMiddleware"


class SelectPdfChatModelMiddleware(
    AgentMiddleware[AgentState[Any], PdfChatModelCallContext | None, Any]
):
    """Install the run-owned model on every model/tool round."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings

    async def awrap_model_call(
        self,
        request: ModelRequest[PdfChatModelCallContext | None],
        handler: Callable[
            [ModelRequest[PdfChatModelCallContext | None]],
            Awaitable[ModelResponse[Any]],
        ],
    ) -> ModelResponse[Any]:
        context = _require_model_call_context(request.runtime.context)
        model = _require_run_model(context)
        execution_ref = _require_run_model_execution_ref(context)
        lowered_messages = lower_model_history(
            request.messages,
            target=execution_ref,
        )
        provider_retry_kinds: list[ProviderRetryKind] = []

        def record_provider_retry(kind: ProviderRetryKind) -> None:
            provider_retry_kinds.append(kind)

        try:
            with observe_provider_retries(record_provider_retry):
                try:
                    response = await handler(
                        request.override(
                            model=model,
                            messages=lowered_messages,
                            # The app stores its own prompts in message history.
                            # Deep Agents emits an empty system prompt by default.
                            system_message=request.system_message
                            if request.system_message is not None
                            and request.system_message.content
                            else None,
                        )
                    )
                except ProviderProtocolMismatchError as mismatch_error:
                    if context.get("runProtocolCorrectionAttempted"):
                        raise mismatch_error.provider_error from mismatch_error
                    if self.settings is None:
                        raise mismatch_error.provider_error from mismatch_error
                    route = context["agentRuntimeOverride"].resolved_route
                    if route is None:
                        raise mismatch_error.provider_error from mismatch_error
                    context["runProtocolCorrectionAttempted"] = True
                    corrected_route = replace(
                        route,
                        api_protocol=mismatch_error.mismatch.required_protocol,
                    )
                    corrected_ref = model_execution_ref_from_route(
                        corrected_route,
                        thinking_enabled=self.settings.llm_thinking_enabled,
                    )
                    try:
                        corrected_model = create_chat_model(
                            settings=self.settings,
                            route=corrected_route,
                        )
                    except ValueError:
                        raise mismatch_error.provider_error from mismatch_error
                    context["runModel"] = corrected_model
                    context["runModelExecutionRef"] = corrected_ref
                    # The first provider request failed even though recovery changes
                    # protocol rather than replaying the same adapter call.
                    record_provider_retry(ProviderRetryKind.PROTOCOL_CORRECTION)
                    try:
                        response = await handler(
                            request.override(
                                model=corrected_model,
                                messages=lower_model_history(
                                    request.messages,
                                    target=corrected_ref,
                                ),
                            )
                        )
                    except BaseException as exc:
                        context["runModel"] = model
                        context["runModelExecutionRef"] = execution_ref
                        if isinstance(exc, ProviderProtocolMismatchError):
                            raise exc.provider_error from exc
                        raise
                    execution_ref = corrected_ref
        except BaseException:
            await _record_failed_provider_retry_sequence(
                context=context,
                retry_kinds=tuple(provider_retry_kinds),
            )
            raise

        def canonicalize_and_annotate(message: BaseMessage) -> BaseMessage:
            annotated = annotate_model_response_message(message, execution_ref)
            if PROVIDER_RETRY_COUNT_METADATA_KEY in annotated.response_metadata:
                raise RuntimeError(
                    "Model output contains reserved provider retry metadata."
                )
            annotated.response_metadata.pop(
                _LEGACY_PROVIDER_RETRY_KINDS_METADATA_KEY,
                None,
            )
            annotated.response_metadata[PROVIDER_RETRY_COUNT_METADATA_KEY] = len(
                provider_retry_kinds
            )
            return canonicalize_pdf_chat_tool_calls(annotated)

        return ModelResponse(
            result=[canonicalize_and_annotate(message) for message in response.result],
            structured_response=response.structured_response,
        )


async def _record_failed_provider_retry_sequence(
    *,
    context: PdfChatModelCallContext,
    retry_kinds: tuple[ProviderRetryKind, ...],
) -> None:
    """Retain bounded retry facts without replacing the provider failure."""

    if not retry_kinds:
        return
    try:
        recorder = ChatObservabilityRecorder(
            correlation=_model_call_correlation(context)
        )
        await recorder.record_provider_retry_sequence(retry_kinds)
    except BaseException:
        # Exhausted provider failure remains primary over best-effort diagnostics.
        pass


class RecordPdfChatModelCallMiddleware(
    AgentMiddleware[AgentState[Any], PdfChatModelCallContext | None, Any]
):
    """Record every underlying model call with the turn correlation context."""

    def __init__(self) -> None:
        super().__init__()

    async def awrap_model_call(
        self,
        request: ModelRequest[PdfChatModelCallContext | None],
        handler: Callable[
            [ModelRequest[PdfChatModelCallContext | None]],
            Awaitable[ModelResponse[Any]],
        ],
    ) -> ModelResponse[Any]:
        context = _require_model_call_context(request.runtime.context)
        accumulator = _require_context_accumulator(context)
        accumulator.record_request(request)
        llm_call_id = new_llm_call_id()
        started_at = perf_counter()
        recorder = ChatObservabilityRecorder(
            correlation=_model_call_correlation(context),
        )
        try:
            response = await handler(request)
        except asyncio.CancelledError as exc:
            try:
                await recorder.record_model_cancellation(
                    llm_call_id=llm_call_id,
                    duration_ms=duration_ms(started_at, perf_counter()),
                    exc=exc,
                )
            except BaseException:
                # Model-call cancellation remains primary over best-effort accounting.
                pass
            raise
        except Exception as exc:
            try:
                await recorder.record_model_failure(
                    llm_call_id=llm_call_id,
                    duration_ms=duration_ms(started_at, perf_counter()),
                    exc=exc,
                )
            except BaseException:
                # Provider failure remains primary over best-effort accounting.
                pass
            raise
        await recorder.record_model_success(
            response=response,
            llm_call_id=llm_call_id,
            duration_ms=duration_ms(started_at, perf_counter()),
        )
        accumulator.record_response(response)
        return response


def _require_model_call_context(
    context: PdfChatModelCallContext | None,
) -> PdfChatModelCallContext:
    if context is None:
        raise RuntimeError("PDF chat model-call context is required.")
    return context


def _require_run_model(context: PdfChatModelCallContext) -> BaseChatModel:
    model = context.get("runModel")
    if not isinstance(model, BaseChatModel):
        raise RuntimeError("PDF chat run-owned model is required.")
    return model


def _require_context_accumulator(
    context: PdfChatModelCallContext,
) -> ChatContextRunAccumulator:
    accumulator = context.get("contextAccumulator")
    if not isinstance(accumulator, ChatContextRunAccumulator):
        raise RuntimeError("PDF chat context accumulator is required.")
    return accumulator


def _require_run_model_execution_ref(
    context: PdfChatModelCallContext,
) -> ModelExecutionRef:
    execution_ref = context.get("runModelExecutionRef")
    if not isinstance(execution_ref, ModelExecutionRef):
        raise RuntimeError("PDF chat run-owned model execution provenance is required.")
    return execution_ref


def _execution_ref_for_run(
    context: PdfChatModelCallContext,
    model: BaseChatModel,
) -> ModelExecutionRef:
    admitted = context["agentRuntimeOverride"].execution_ref
    if admitted is not None:
        return admitted

    model_name = getattr(model, "model", None)
    if not isinstance(model_name, str) or not model_name.strip():
        identifying = getattr(model, "_identifying_params", {})
        candidate = identifying.get("model") if isinstance(identifying, dict) else None
        model_name = (
            candidate
            if isinstance(candidate, str) and candidate.strip()
            else type(model).__name__
        )
    provider = str(getattr(model, "_llm_type", type(model).__name__))
    return environment_model_execution_ref(
        provider=provider,
        model=model_name,
        adapter_family=provider,
    )


def _model_call_correlation(
    context: PdfChatModelCallContext,
) -> CorrelationSnapshot:
    """Build the correlation snapshot carried across the model boundary."""
    try:
        request_id = context["correlationRequestId"]
        thread_id = context["correlationThreadId"]
        chat_message_id = context["correlationChatMessageId"]
        chat_turn_id = context["correlationChatTurnId"]
    except KeyError as exc:
        missing_key = str(exc.args[0])
        field_label = _CORRELATION_CONTEXT_FIELD_LABELS.get(
            missing_key,
            missing_key,
        )
        raise RuntimeError(
            f"PDF chat model-call context is missing {field_label}."
        ) from exc
    if not isinstance(request_id, str) or not request_id.strip():
        raise RuntimeError("PDF chat model-call context is missing request id.")
    return CorrelationSnapshot(
        request_id=request_id,
        project_id=parse_optional_uuid_boundary(
            context["project_id"],
            "project_id",
        ),
        thread_id=_required_context_uuid(
            thread_id,
            "thread_id",
        ),
        chat_message_id=_required_context_uuid(
            chat_message_id,
            "chat_message_id",
        ),
        chat_turn_id=_required_context_uuid(
            chat_turn_id,
            "chat_turn_id",
        ),
    )


_CORRELATION_CONTEXT_FIELD_LABELS = {
    "correlationRequestId": "request id",
    "correlationThreadId": "thread_id",
    "correlationChatMessageId": "chat_message_id",
    "correlationChatTurnId": "chat_turn_id",
}


def _required_context_uuid(
    value: object,
    field_name: str,
) -> UUID:
    if value is None:
        raise RuntimeError(f"PDF chat model-call context is missing {field_name}.")
    parsed_value = parse_optional_uuid_boundary(value, field_name)
    if parsed_value is None:
        raise RuntimeError(f"PDF chat model-call context is missing {field_name}.")
    return parsed_value


def _registered_tool_names(
    *,
    tools: Sequence[BaseTool],
    middleware: Sequence[AgentMiddleware],
) -> set[str]:
    names = {
        _require_base_tool(tool_like, source="PDF chat tools").name
        for tool_like in tools
    }
    for item in middleware:
        for tool_like in getattr(item, "tools", ()) or ():
            tool = _require_base_tool(
                tool_like,
                source="PDF chat middleware tools",
            )
            names.add(tool.name)
    return names


def _require_base_tool(tool_like: object, *, source: str) -> BaseTool:
    if not isinstance(tool_like, BaseTool):
        raise TypeError(f"{source} must be BaseTool instances.")
    return tool_like


__all__ = [
    "ContextPdfChatModelResolver",
    "FixedPdfChatModelResolver",
    "PdfChatModelResolver",
    "create_pdf_chat_agent",
    "PdfChatAgent",
]
