"""Per-request and execution-time authorization for external-source tools."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
)
from langchain_core.tools import BaseTool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.types import ExternalSourceSearchSourceName
from app.chat.agent.tool.errors import ModelToolUnavailableError
from app.chat.assistant_payloads import PDF_CHAT_TOOL_INPUT_TYPES
from app.external_sources.models import ExternalSourcePreferenceSource
from app.settings.external_sources import ExternalSourceSettingsService


ARXIV_TOOL_NAMES = frozenset({"arxiv_search", "arxiv_read"})
LOCAL_EXTERNAL_SOURCE_TOOL_NAMES = frozenset(
    {"external_source_search", "external_source_fetch"}
)
LOCAL_EXTERNAL_SOURCE_ORDER: tuple[ExternalSourceSearchSourceName, ...] = (
    "nlab",
    "stacks",
    "wikipedia",
)
_SOURCE_LABELS = {
    "nlab": "nLab",
    "stacks": "Stacks Project",
    "arxiv": "arXiv",
    "wikipedia": "Wikipedia",
}


@dataclass(frozen=True, slots=True)
class ExternalSourceAuthorizationSnapshot:
    """One request/task-scoped view of committed external-source preferences."""

    enabled_sources: frozenset[ExternalSourcePreferenceSource]

    @property
    def arxiv_enabled(self) -> bool:
        return ExternalSourcePreferenceSource.ARXIV in self.enabled_sources

    @property
    def enabled_local_sources(self) -> tuple[ExternalSourceSearchSourceName, ...]:
        return tuple(
            cast(ExternalSourceSearchSourceName, source)
            for source in LOCAL_EXTERNAL_SOURCE_ORDER
            if ExternalSourcePreferenceSource(source) in self.enabled_sources
        )

    def allows(self, source: ExternalSourcePreferenceSource | str) -> bool:
        return ExternalSourcePreferenceSource(source) in self.enabled_sources


async def load_external_source_authorization(
    session_factory: async_sessionmaker[AsyncSession],
) -> ExternalSourceAuthorizationSnapshot:
    """Read committed preferences in a fresh task-scoped database session."""

    async with session_factory() as session:
        settings = await ExternalSourceSettingsService(session).list()
    return ExternalSourceAuthorizationSnapshot(
        enabled_sources=frozenset(
            ExternalSourcePreferenceSource(setting.source)
            for setting in settings
            if setting.enabled
        )
    )


class ExternalSourceToolAuthorizationMiddleware(
    AgentMiddleware[AgentState[Any], Any, Any]
):
    """Filter and describe tools from durable preferences on every model call."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        super().__init__()
        self._session_factory = session_factory

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        tools = await authorized_model_tools(
            request.tools,
            session_factory=self._session_factory,
        )
        context = request.runtime.context
        if isinstance(context, dict):
            context["authorizedModelToolNames"] = tuple(
                sorted(tool.name for tool in tools)
            )
        framework_tools: list[BaseTool | dict[str, Any]] = [*tools]
        return await handler(request.override(tools=framework_tools))


async def authorized_model_tools(
    tools: Sequence[BaseTool | dict[str, Any]],
    *,
    session_factory: async_sessionmaker[AsyncSession],
) -> list[BaseTool]:
    """Project registered tools through the same durable request authorization."""

    authorization = await load_external_source_authorization(session_factory)
    canonical_tools: list[BaseTool] = []
    for tool in tools:
        if not isinstance(tool, BaseTool):
            raise TypeError("PDF chat model tools must be BaseTool instances.")
        canonical_tools.append(tool)
    return _authorized_model_tools(canonical_tools, authorization)


def _authorized_model_tools(
    tools: Sequence[BaseTool],
    authorization: ExternalSourceAuthorizationSnapshot,
) -> list[BaseTool]:
    visible: list[BaseTool] = []
    enabled_local_sources = authorization.enabled_local_sources
    for tool in tools:
        name = tool.name
        if name in ARXIV_TOOL_NAMES and not authorization.arxiv_enabled:
            continue
        if name in LOCAL_EXTERNAL_SOURCE_TOOL_NAMES:
            if not enabled_local_sources:
                continue
            tool = _with_local_model_contract(tool, name, enabled_local_sources)
        tool = _with_closed_model_contract(tool)
        visible.append(tool)
    return visible


def _with_closed_model_contract(
    tool: BaseTool,
) -> BaseTool:
    """Close the exact object schema advertised to the provider."""

    input_type = PDF_CHAT_TOOL_INPUT_TYPES.get(tool.name)
    if input_type is not None:
        schema = input_type.model_json_schema()
    else:
        schema = tool.tool_call_schema
        if not isinstance(schema, dict):
            schema = getattr(schema, "model_json_schema")()
    closed_schema = deepcopy(schema)
    closed_schema["additionalProperties"] = False
    return tool.model_copy(update={"args_schema": closed_schema})


async def require_arxiv_authorized(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    authorization = await load_external_source_authorization(session_factory)
    if not authorization.arxiv_enabled:
        raise ModelToolUnavailableError(
            "arXiv access is disabled. Enable it in External sources settings or "
            "use another available source."
        )


async def authorize_local_search_sources(
    session_factory: async_sessionmaker[AsyncSession],
    requested_sources: tuple[ExternalSourceSearchSourceName, ...],
) -> tuple[ExternalSourceSearchSourceName, ...]:
    authorization = await load_external_source_authorization(session_factory)
    enabled_sources = authorization.enabled_local_sources
    if not requested_sources:
        if not enabled_sources:
            raise ModelToolUnavailableError(
                "Local external-source access is disabled. Enable a source in External "
                "sources settings or use another available tool."
            )
        return enabled_sources

    disabled = tuple(
        source
        for source in requested_sources
        if not authorization.allows(ExternalSourcePreferenceSource(source))
    )
    if disabled:
        labels = _format_source_labels(disabled)
        raise ModelToolUnavailableError(
            f"{labels} access is disabled. Choose an enabled source or update External "
            "sources settings."
        )
    return requested_sources


def _with_local_model_contract(
    tool: BaseTool,
    name: str,
    enabled_sources: tuple[ExternalSourceSearchSourceName, ...],
) -> BaseTool:
    description = local_external_source_tool_description(name, enabled_sources)
    return tool.model_copy(update={"description": description})


def local_external_source_tool_description(
    tool_name: str | None,
    enabled_sources: tuple[ExternalSourceSearchSourceName, ...],
) -> str:
    labels = _format_source_labels(enabled_sources)
    if tool_name == "external_source_search":
        return (
            f"Search enabled sources: {labels}. Pass a non-empty query. Omit sources "
            "(default []) to search all, or pass an enabled subset. Each reports "
            "success, no_results, or error independently, with up to five results "
            "per source. Pass returned read_ref values unchanged to "
            "external_source_fetch."
        )
    return (
        f"Read one passage from enabled sources: {labels}. Pass read_ref unchanged "
        "from search, linked_articles, or a prior next_read_ref. Continue with "
        "next_read_ref; null means end. Invalid or stale refs require a new search; "
        "arbitrary URLs are rejected."
    )


def _format_source_labels(sources: Sequence[str]) -> str:
    labels = [_SOURCE_LABELS[source] for source in sources]
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return f"{', '.join(labels[:-1])}, and {labels[-1]}"


__all__ = [
    "ARXIV_TOOL_NAMES",
    "LOCAL_EXTERNAL_SOURCE_TOOL_NAMES",
    "ExternalSourceAuthorizationSnapshot",
    "ExternalSourceToolAuthorizationMiddleware",
    "authorized_model_tools",
    "authorize_local_search_sources",
    "load_external_source_authorization",
    "local_external_source_tool_description",
    "require_arxiv_authorized",
]
