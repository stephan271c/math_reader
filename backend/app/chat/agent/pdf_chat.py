from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from time import perf_counter
from typing import Any, Protocol
from uuid import UUID

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    wrap_model_call,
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
from app.chat.agent.tool_call_safety import (
    build_tool_call_safety_middleware,
    build_tool_call_safety_tools,
)
from app.chat.agent.tool.registration import build_pdf_chat_tools
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.correlation import parse_optional_uuid_boundary
from app.chat.context.types import PdfChatModelCallContext
from app.chat.observability import (
    ChatObservabilityRecorder,
    duration_ms,
    new_llm_call_id,
)
from app.observability.contracts import CorrelationSnapshot


class PdfChatAgent(Protocol):
    def astream(
        self,
        input: PdfTurnAgentInput,
        *,
        config: RunnableConfig | None = None,
        context: PdfChatModelCallContext,
        stream_mode: Any = None,
        version: str | None = None,
    ) -> AsyncIterator[Any]: ...

    async def ainvoke(
        self,
        input: PdfTurnAgentInput,
        *,
        config: RunnableConfig | None = None,
        context: PdfChatModelCallContext,
        **kwargs: Any,
    ) -> Any: ...

    async def aget_state(
        self,
        config: RunnableConfig,
        *,
        subgraphs: bool = False,
    ) -> StateSnapshot: ...


def create_pdf_chat_agent(
    *,
    model: str | BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    session_factory_provider: Callable[
        [], async_sessionmaker[AsyncSession]
    ] = get_session_factory,
    middleware: list[AgentMiddleware] | None = None,
) -> PdfChatAgent:
    extra_middleware = list(middleware or ())
    rag_tools = build_pdf_chat_tools(session_factory_provider=session_factory_provider)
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

    @wrap_model_call
    async def select_pdf_chat_model(
        request: ModelRequest[PdfChatModelCallContext],
        handler: Callable[
            [ModelRequest[PdfChatModelCallContext]], Awaitable[ModelResponse]
        ],
    ) -> ModelResponse:
        context = _require_model_call_context(request.runtime.context)
        model = explicit_model or create_chat_model(context=context)
        return await handler(request.override(model=model))

    @wrap_model_call
    async def record_pdf_chat_model_call(
        request: ModelRequest[PdfChatModelCallContext],
        handler: Callable[
            [ModelRequest[PdfChatModelCallContext]], Awaitable[ModelResponse]
        ],
    ) -> ModelResponse:
        context = _require_model_call_context(request.runtime.context)
        model = request.model
        llm_call_id = new_llm_call_id()
        started_at = perf_counter()
        recorder = ChatObservabilityRecorder(
            session_factory_provider(),
            get_settings(),
            correlation=_model_call_correlation(context),
        )
        try:
            response = await handler(request)
        except Exception as exc:
            await recorder.record_model_failure(
                model=model,
                llm_call_id=llm_call_id,
                duration_ms=duration_ms(started_at),
                exc=exc,
            )
            raise
        await recorder.record_model_success(
            model=model,
            response=response,
            llm_call_id=llm_call_id,
            duration_ms=duration_ms(started_at),
        )
        return response

    agent = create_agent(
        model=explicit_model or EchoChatModel(),
        tools=tools,
        middleware=[
            select_pdf_chat_model,
            *safety_middleware,
            *extra_middleware,
            record_pdf_chat_model_call,
        ],
        context_schema=PdfChatModelCallContext,
        checkpointer=checkpointer,
        name="pdf_chat",
    )
    return agent


def get_pdf_chat_agent() -> PdfChatAgent:
    return create_pdf_chat_agent()


def _resolve_explicit_model(model: str | BaseChatModel | None) -> BaseChatModel | None:
    if model is None:
        return None
    if isinstance(model, BaseChatModel):
        return model
    return create_chat_model(model=model)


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
    "get_pdf_chat_agent",
    "PdfChatAgent",
]
