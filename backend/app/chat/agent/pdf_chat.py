from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from time import perf_counter
from typing import Any, Literal, Protocol, cast
from uuid import UUID

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentState,
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import StateSnapshot
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.db.session import get_session_factory
from app.chat.agent.chat_model import EchoChatModel, create_chat_model
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.agent.tool_call_safety import (
    ChatAgentMiddleware,
    build_tool_call_safety_middleware,
    build_tool_call_safety_tools,
)
from app.chat.agent.tool.registration import build_pdf_chat_tools
from app.chat.correlation import parse_optional_uuid_boundary
from app.chat.context.types import PdfChatModelCallContext
from app.chat.observability import (
    ChatObservabilityRecorder,
    new_llm_call_id,
)
from app.observability.contracts import CorrelationSnapshot
from app.observability.timing import duration_ms_since


type PdfChatStreamMode = (
    Literal["values", "updates", "messages"] | Sequence[Literal["updates", "messages"]]
)
type PdfChatStreamVersion = Literal["v1", "v2"]


class PdfChatAgent(Protocol):
    def astream(
        self,
        input: PdfTurnAgentInput,
        config: RunnableConfig | None = None,
        *,
        context: PdfChatModelCallContext,
        stream_mode: PdfChatStreamMode | None = None,
        version: PdfChatStreamVersion = "v1",
    ) -> AsyncIterator[Any]: ...

    async def ainvoke(
        self,
        input: PdfTurnAgentInput,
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


class _CompiledPdfChatGraph(Protocol):
    def astream(
        self,
        input: PdfTurnAgentInput,
        config: RunnableConfig | None = None,
        *,
        context: PdfChatModelCallContext | None = None,
        stream_mode: Any = None,
        version: Any = "v1",
        **kwargs: Any,
    ) -> AsyncIterator[Any]: ...

    async def ainvoke(
        self,
        input: PdfTurnAgentInput,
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


class _PdfChatAgentAdapter:
    def __init__(self, compiled_graph: _CompiledPdfChatGraph) -> None:
        self._compiled_graph = compiled_graph

    def astream(
        self,
        input: PdfTurnAgentInput,
        config: RunnableConfig | None = None,
        *,
        context: PdfChatModelCallContext,
        stream_mode: PdfChatStreamMode | None = None,
        version: PdfChatStreamVersion = "v1",
    ) -> AsyncIterator[Any]:
        return self._compiled_graph.astream(
            input,
            config=config,
            context=_require_model_call_context(context),
            stream_mode=stream_mode,
            version=version,
        )

    async def ainvoke(
        self,
        input: PdfTurnAgentInput,
        config: RunnableConfig | None = None,
        *,
        context: PdfChatModelCallContext,
        stream_mode: Literal["values"] = "values",
        version: PdfChatStreamVersion = "v1",
    ) -> Any:
        return await self._compiled_graph.ainvoke(
            input,
            config=config,
            context=_require_model_call_context(context),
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


def create_pdf_chat_agent(
    *,
    model: str | BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    session_factory_provider: Callable[
        [], async_sessionmaker[AsyncSession]
    ] = get_session_factory,
    middleware: Sequence[ChatAgentMiddleware] | None = None,
    allow_non_postgres_retrieval_fallback: bool = False,
) -> PdfChatAgent:
    extra_middleware = list(middleware or ())
    rag_tools = build_pdf_chat_tools(
        session_factory_provider=session_factory_provider,
        allow_non_postgres_retrieval_fallback=allow_non_postgres_retrieval_fallback,
    )
    visible_tool_names = _registered_tool_names(
        tools=rag_tools,
        middleware=extra_middleware,
    )
    safety_tools = build_tool_call_safety_tools(
        available_tool_names=visible_tool_names,
    )
    tools = [*rag_tools, *safety_tools]
    registered_tool_names = visible_tool_names | _registered_tool_names(
        tools=safety_tools,
        middleware=(),
    )
    safety_middleware = build_tool_call_safety_middleware(
        registered_tool_names=registered_tool_names,
    )
    explicit_model = _resolve_explicit_model(model)

    agent = create_agent(
        model=explicit_model or EchoChatModel(),
        tools=tools,
        middleware=[
            SelectPdfChatModelMiddleware(explicit_model=explicit_model),
            *safety_middleware,
            *extra_middleware,
            RecordPdfChatModelCallMiddleware(
                session_factory_provider=session_factory_provider,
            ),
        ],
        context_schema=PdfChatModelCallContext,
        checkpointer=checkpointer,
        name="pdf_chat",
    )
    # LangGraph's compiled graph exposes optional context and broad kwargs.
    # Keep that shape here so internal callers use the app-owned contract.
    return _PdfChatAgentAdapter(cast(_CompiledPdfChatGraph, agent))


class SelectPdfChatModelMiddleware(
    AgentMiddleware[AgentState[Any], PdfChatModelCallContext | None, Any]
):
    def __init__(self, *, explicit_model: BaseChatModel | None) -> None:
        super().__init__()
        self._explicit_model = explicit_model

    async def awrap_model_call(
        self,
        request: ModelRequest[PdfChatModelCallContext | None],
        handler: Callable[
            [ModelRequest[PdfChatModelCallContext | None]],
            Awaitable[ModelResponse[Any]],
        ],
    ) -> ModelResponse[Any]:
        context = _require_model_call_context(request.runtime.context)
        model = self._explicit_model or create_chat_model(context=context)
        return await handler(request.override(model=model))


class RecordPdfChatModelCallMiddleware(
    AgentMiddleware[AgentState[Any], PdfChatModelCallContext | None, Any]
):
    def __init__(
        self,
        *,
        session_factory_provider: Callable[[], async_sessionmaker[AsyncSession]],
    ) -> None:
        super().__init__()
        self._session_factory_provider = session_factory_provider

    async def awrap_model_call(
        self,
        request: ModelRequest[PdfChatModelCallContext | None],
        handler: Callable[
            [ModelRequest[PdfChatModelCallContext | None]],
            Awaitable[ModelResponse[Any]],
        ],
    ) -> ModelResponse[Any]:
        context = _require_model_call_context(request.runtime.context)
        model = request.model
        llm_call_id = new_llm_call_id()
        started_at = perf_counter()
        recorder = ChatObservabilityRecorder(
            self._session_factory_provider(),
            get_settings(),
            correlation=_model_call_correlation(context),
        )
        try:
            response = await handler(request)
        except Exception as exc:
            await recorder.record_model_failure(
                model=model,
                llm_call_id=llm_call_id,
                duration_ms=duration_ms_since(started_at),
                exc=exc,
            )
            raise
        await recorder.record_model_success(
            model=model,
            response=response,
            llm_call_id=llm_call_id,
            duration_ms=duration_ms_since(started_at),
        )
        return response


def _resolve_explicit_model(model: str | BaseChatModel | None) -> BaseChatModel | None:
    if model is None:
        return None
    if isinstance(model, BaseChatModel):
        return model
    return create_chat_model(model_name=model)


def _require_model_call_context(
    context: PdfChatModelCallContext | None,
) -> PdfChatModelCallContext:
    if context is None:
        raise RuntimeError("PDF chat model-call context is required.")
    return context


def _model_call_correlation(
    context: PdfChatModelCallContext,
) -> CorrelationSnapshot:
    try:
        request_id = context["observabilityRequestId"]
        thread_id = context["observabilityThreadId"]
        chat_message_id = context["observabilityChatMessageId"]
        chat_turn_id = context["observabilityChatTurnId"]
    except KeyError as exc:
        missing_key = str(exc.args[0])
        field_label = _OBSERVABILITY_CONTEXT_FIELD_LABELS.get(
            missing_key,
            missing_key,
        )
        raise RuntimeError(
            f"PDF chat model-call context is missing {field_label}."
        ) from exc
    return CorrelationSnapshot(
        request_id=_required_context_str(
            request_id,
            "request id",
        ),
        project_id=parse_optional_uuid_boundary(
            context.get("project_id"),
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


_OBSERVABILITY_CONTEXT_FIELD_LABELS = {
    "observabilityRequestId": "request id",
    "observabilityThreadId": "thread_id",
    "observabilityChatMessageId": "chat_message_id",
    "observabilityChatTurnId": "chat_turn_id",
}


def _required_context_str(
    value: object,
    label: str,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(f"PDF chat model-call context is missing {label}.")
    return value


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
    "create_pdf_chat_agent",
    "PdfChatAgent",
]
