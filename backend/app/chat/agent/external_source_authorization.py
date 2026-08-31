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
from langchain_core.tools import BaseTool, ToolException
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.types import ExternalSourceSearchSourceName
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
        return await handler(request.override(tools=tools))


async def authorized_model_tools(
    tools: Sequence[BaseTool | dict[str, Any]],
    *,
    session_factory: async_sessionmaker[AsyncSession],
) -> list[BaseTool | dict[str, Any]]:
    """Project registered tools through the same durable request authorization."""

    authorization = await load_external_source_authorization(session_factory)
    return _authorized_model_tools(tools, authorization)


def _authorized_model_tools(
    tools: Sequence[BaseTool | dict[str, Any]],
    authorization: ExternalSourceAuthorizationSnapshot,
) -> list[BaseTool | dict[str, Any]]:
    visible: list[BaseTool | dict[str, Any]] = []
    enabled_local_sources = authorization.enabled_local_sources
    for tool in tools:
        name = _tool_name(tool)
        if name in ARXIV_TOOL_NAMES and not authorization.arxiv_enabled:
            continue
        if name in LOCAL_EXTERNAL_SOURCE_TOOL_NAMES:
            if not enabled_local_sources:
                continue
            tool = _with_local_model_contract(tool, name, enabled_local_sources)
        visible.append(tool)
    return visible


async def require_arxiv_authorized(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    authorization = await load_external_source_authorization(session_factory)
    if not authorization.arxiv_enabled:
        raise ToolException("arXiv access is disabled in External sources settings.")


async def authorize_local_search_sources(
    session_factory: async_sessionmaker[AsyncSession],
    requested_sources: tuple[ExternalSourceSearchSourceName, ...],
) -> tuple[ExternalSourceSearchSourceName, ...]:
    authorization = await load_external_source_authorization(session_factory)
    enabled_sources = authorization.enabled_local_sources
    if not requested_sources:
        if not enabled_sources:
            raise ToolException(
                "Local external-source access is disabled in External sources settings."
            )
        return enabled_sources

    disabled = tuple(
        source
        for source in requested_sources
        if not authorization.allows(ExternalSourcePreferenceSource(source))
    )
    if disabled:
        labels = _format_source_labels(disabled)
        raise ToolException(
            f"{labels} access is disabled in External sources settings."
        )
    return requested_sources


def _tool_name(tool: BaseTool | dict[str, Any]) -> str | None:
    if isinstance(tool, BaseTool):
        return tool.name
    name = tool.get("name")
    if isinstance(name, str) and name:
        return name
    function = tool.get("function")
    if isinstance(function, dict):
        name = function.get("name")
        if isinstance(name, str) and name:
            return name
    return None


def _with_local_model_contract(
    tool: BaseTool | dict[str, Any],
    name: str | None,
    enabled_sources: tuple[ExternalSourceSearchSourceName, ...],
) -> BaseTool | dict[str, Any]:
    description = _local_tool_description(name, enabled_sources)
    if isinstance(tool, BaseTool):
        schema = tool.tool_call_schema
        if not isinstance(schema, dict):
            schema = getattr(schema, "model_json_schema")()
        return tool.model_copy(
            update={
                "args_schema": _local_tool_input_schema(
                    name,
                    schema,
                    enabled_sources,
                ),
                "description": description,
            }
        )
    function = tool.get("function")
    if isinstance(function, dict):
        return {
            **tool,
            "function": _with_provider_local_contract(
                function,
                name,
                description,
                enabled_sources,
            ),
        }
    return _with_provider_local_contract(
        tool,
        name,
        description,
        enabled_sources,
    )


def _with_provider_local_contract(
    tool: dict[str, Any],
    name: str | None,
    description: str,
    enabled_sources: tuple[ExternalSourceSearchSourceName, ...],
) -> dict[str, Any]:
    updated = {**tool, "description": description}
    for schema_key in ("parameters", "input_schema"):
        schema = tool.get(schema_key)
        if isinstance(schema, dict):
            updated[schema_key] = _local_tool_input_schema(
                name,
                schema,
                enabled_sources,
            )
    return updated


def _local_tool_input_schema(
    tool_name: str | None,
    schema: dict[str, Any],
    enabled_sources: tuple[ExternalSourceSearchSourceName, ...],
) -> dict[str, Any]:
    narrowed = deepcopy(schema)
    properties = narrowed.get("properties")
    if not isinstance(properties, dict):
        raise TypeError(f"{tool_name} input schema must define object properties.")

    source_schema = properties.get("source")
    if tool_name == "external_source_search":
        sources_schema = properties.get("sources")
        if not isinstance(sources_schema, dict):
            raise TypeError("external_source_search input schema must define sources.")
        source_schema = sources_schema.get("items")
    if not isinstance(source_schema, dict):
        raise TypeError(f"{tool_name} input schema must define a source enum.")

    source_schema.pop("const", None)
    source_schema["enum"] = list(enabled_sources)
    return narrowed


def _local_tool_description(
    tool_name: str | None,
    enabled_sources: tuple[ExternalSourceSearchSourceName, ...],
) -> str:
    labels = _format_source_labels(enabled_sources)
    if tool_name == "external_source_search":
        return (
            f"Search indexed passages in the enabled local sources: {labels}. "
            "Omit sources to search every enabled source, or pass an enabled subset. "
            "Results include source/article/offset references accepted directly by "
            "external_source_fetch. If a source reports an error, retry only when "
            "retryable is true and never guess a missing article key."
        )
    return (
        f"Read numbered Markdown lines from the enabled local sources: {labels}. "
        "Pass source, article, and offset unchanged from a returned reference. If it "
        "is rejected, run external_source_search again; never substitute a title."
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
    "require_arxiv_authorized",
]
