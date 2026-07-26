"""Safety middleware for model-issued PDF chat tool calls.

The model sees only domain tools. Hidden safety middleware repairs unavailable
tool names, patches interrupted tool-call history, and stops repeated call loops.
"""

from __future__ import annotations

import json
import logging
import re
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from difflib import get_close_matches
from typing import Any

from langchain.agents.middleware import (
    AgentState,
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallLimitMiddleware,
    hook_config,
)
from langchain.tools import tool
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.config import get_config
from langgraph.runtime import Runtime
from langgraph.types import Overwrite

logger = logging.getLogger(__name__)

ChatAgentMiddleware = AgentMiddleware[Any, Any, Any]

INVALID_TOOL_NAME = "invalid_tool"
SAFETY_TOOL_NAMES: set[str] = {INVALID_TOOL_NAME}
PDF_CHAT_MODEL_CALL_RUN_LIMIT = 12
PDF_CHAT_TOOL_CALL_RUN_LIMIT = 20
REPEATED_TOOL_CALL_THRESHOLD = 3
REPEATED_TOOL_CALL_STOP_MESSAGE = (
    "I appear to be repeating the same tool call and cannot make further "
    "progress from the available context. I will stop here rather than loop."
)


def build_tool_call_safety_tools(*, available_tool_names: set[str]) -> list[BaseTool]:
    """Build hidden recovery tools for invalid model-issued tool names."""
    available_tools = tuple(sorted(available_tool_names - SAFETY_TOOL_NAMES))

    @tool
    def invalid_tool(tool: str, error: str) -> str:
        """Internal fallback for unavailable tool names."""
        available = ", ".join(available_tools)
        return (
            f"The tool `{tool}` is not available: {error} Use one of: {available}. "
            "Read the tool descriptions and try again with valid arguments."
        )

    return [invalid_tool]


def build_tool_call_safety_middleware(
    *,
    registered_tool_names: set[str],
    model_call_run_limit: int | None = PDF_CHAT_MODEL_CALL_RUN_LIMIT,
    tool_call_run_limit: int | None = PDF_CHAT_TOOL_CALL_RUN_LIMIT,
    repeated_tool_call_threshold: int = REPEATED_TOOL_CALL_THRESHOLD,
) -> list[ChatAgentMiddleware]:
    """Return the ordered safety middleware applied around PDF chat tools."""
    middleware: list[ChatAgentMiddleware] = [HideSafetyToolsMiddleware()]

    _validate_run_limit("model_call_run_limit", model_call_run_limit)
    _validate_run_limit("tool_call_run_limit", tool_call_run_limit)

    if model_call_run_limit is not None:
        middleware.append(
            ModelCallLimitMiddleware(
                run_limit=model_call_run_limit,
                exit_behavior="end",
            )
        )

    if tool_call_run_limit is not None:
        middleware.append(
            ToolCallLimitMiddleware(
                run_limit=tool_call_run_limit,
                exit_behavior="continue",
            )
        )

    # Adapted from deepagents.middleware.patch_tool_calls. This keeps message
    # history structurally valid when a prior run stopped after an AI tool call
    # but before the corresponding ToolMessage was recorded.
    middleware.append(PatchToolCallsMiddleware())

    middleware.append(
        RepeatedToolCallMiddleware(threshold=repeated_tool_call_threshold)
    )
    middleware.append(
        ToolCallNameRepairMiddleware(registered_tool_names=registered_tool_names)
    )
    return middleware


def _validate_run_limit(name: str, value: int | None) -> None:
    if value is not None and value < 1:
        raise ValueError(f"{name} must be at least 1, or None to disable.")


class ToolCallNameRepairMiddleware(AgentMiddleware[AgentState[Any], Any, Any]):
    """Route misspelled tool names before LangGraph tries to execute them.

    Exact, case-insensitive, and separator-normalized matches are allowed;
    fuzzy matching stays opt-in to avoid silently choosing the wrong tool.
    """

    def __init__(
        self,
        *,
        registered_tool_names: set[str],
        invalid_tool_name: str = INVALID_TOOL_NAME,
        enable_fuzzy_matching: bool = False,
        fuzzy_match_cutoff: float = 0.85,
    ) -> None:
        super().__init__()
        self._registered = set(registered_tool_names)
        self._invalid_tool_name = invalid_tool_name
        self._enable_fuzzy_matching = enable_fuzzy_matching
        self._fuzzy_match_cutoff = fuzzy_match_cutoff
        self._registered_lower = {name.lower(): name for name in self._registered}
        self._registered_normalized = {
            _normalize_tool_name(name): name for name in self._registered
        }

    def after_model(
        self,
        state: AgentState[Any],
        runtime: Runtime[Any],
    ) -> dict[str, Any] | None:
        del runtime
        messages = state.get("messages") or []
        if not messages:
            return None
        latest = messages[-1]
        if not isinstance(latest, AIMessage) or not latest.tool_calls:
            return None

        repaired_calls: list[dict[str, Any]] = []
        changed = False
        for raw_call in latest.tool_calls:
            call = _coerce_tool_call(raw_call)
            original_name = call.get("name")
            repaired_name = (
                self._repair_tool_name(original_name)
                if isinstance(original_name, str)
                else None
            )
            if repaired_name is not None:
                if repaired_name != original_name:
                    logger.debug(
                        "Repaired tool call name %r to %r",
                        original_name,
                        repaired_name,
                    )
                    call["name"] = repaired_name
                    changed = True
                repaired_calls.append(call)
                continue

            if self._invalid_tool_name in self._registered:
                logger.debug(
                    "Routing unknown tool call %r to %s",
                    original_name,
                    self._invalid_tool_name,
                )
                call["name"] = self._invalid_tool_name
                call["args"] = _invalid_tool_args(
                    original_name=original_name,
                    registered_tool_names=self._registered,
                )
                changed = True
            else:
                logger.warning(
                    "Could not route unknown tool call %r because %s is not registered",
                    original_name,
                    self._invalid_tool_name,
                )
            repaired_calls.append(call)

        if not changed:
            return None
        return {"messages": [latest.model_copy(update={"tool_calls": repaired_calls})]}

    async def aafter_model(
        self,
        state: AgentState[Any],
        runtime: Runtime[Any],
    ) -> dict[str, Any] | None:
        return self.after_model(state, runtime)

    def _repair_tool_name(self, name: str) -> str | None:
        if name in self._registered:
            return name
        lowered = name.lower()
        if lowered in self._registered_lower:
            return self._registered_lower[lowered]
        normalized = _normalize_tool_name(name)
        if normalized in self._registered_normalized:
            return self._registered_normalized[normalized]
        if self._enable_fuzzy_matching:
            matches = get_close_matches(
                name,
                list(self._registered),
                n=1,
                cutoff=self._fuzzy_match_cutoff,
            )
            if matches:
                return matches[0]
        return None


class HideSafetyToolsMiddleware(AgentMiddleware[AgentState[Any], Any, Any]):
    """Hide recovery-only tools from the model-facing tool list."""

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        return handler(request.override(tools=_visible_model_tools(request.tools)))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        return await handler(
            request.override(tools=_visible_model_tools(request.tools))
        )


class PatchToolCallsMiddleware(AgentMiddleware[AgentState[Any], Any, Any]):
    """Insert synthetic ToolMessages for interrupted calls before replay."""

    def before_agent(
        self,
        state: AgentState[Any],
        runtime: Runtime[Any],
    ) -> dict[str, Any] | None:
        del runtime
        messages = state.get("messages") or []
        if not messages:
            return None

        last_tool_message_positions = _last_tool_message_positions(messages)
        patched_messages = []
        changed = False
        for index, message in enumerate(messages):
            patched_messages.append(message)
            if not isinstance(message, AIMessage) or not message.tool_calls:
                continue

            for raw_call in message.tool_calls:
                call = _coerce_tool_call(raw_call)
                call_id = call.get("id")
                name = call.get("name")
                if not isinstance(call_id, str) or not isinstance(name, str):
                    continue
                if last_tool_message_positions.get(call_id, -1) > index:
                    continue

                changed = True
                patched_messages.append(
                    ToolMessage(
                        content=(
                            f"Tool call {name} with id {call_id} was cancelled - "
                            "another message came in before it could be completed."
                        ),
                        name=name,
                        tool_call_id=call_id,
                    )
                )

        if not changed:
            return None
        return {"messages": Overwrite(patched_messages)}

    async def abefore_agent(
        self,
        state: AgentState[Any],
        runtime: Runtime[Any],
    ) -> dict[str, Any] | None:
        return self.before_agent(state, runtime)


def _last_tool_message_positions(messages: Sequence[object]) -> dict[str, int]:
    """Index the last result position for each tool-call id.

    Duplicate ids intentionally use their last result. This preserves the
    positional repair rule: one later result completes every earlier call with
    that id, while a result before a repeated call does not complete it.
    """

    return {
        message.tool_call_id: index
        for index, message in enumerate(messages)
        if isinstance(message, ToolMessage)
    }


class RepeatedToolCallMiddleware(AgentMiddleware[AgentState[Any], Any, Any]):
    """Best-effort repeated tool-call guard with process-local run state.

    The sliding windows are intentionally not checkpointed. Chat turns are
    serialized per thread by the process-local retained-run manager.
    """

    def __init__(self, *, threshold: int = REPEATED_TOOL_CALL_THRESHOLD) -> None:
        super().__init__()
        if threshold < 2:
            raise ValueError("Repeated tool-call threshold must be at least 2.")
        self._threshold = threshold
        self._windows: dict[str, deque[str]] = {}

    def before_agent(
        self,
        state: AgentState[Any],
        runtime: Runtime[Any],
    ) -> dict[str, Any] | None:
        del state, runtime
        self._windows.pop(_thread_id(), None)
        return None

    async def abefore_agent(
        self,
        state: AgentState[Any],
        runtime: Runtime[Any],
    ) -> dict[str, Any] | None:
        return self.before_agent(state, runtime)

    def after_agent(
        self,
        state: AgentState[Any],
        runtime: Runtime[Any],
    ) -> dict[str, Any] | None:
        del state, runtime
        self._windows.pop(_thread_id(), None)
        return None

    async def aafter_agent(
        self,
        state: AgentState[Any],
        runtime: Runtime[Any],
    ) -> dict[str, Any] | None:
        return self.after_agent(state, runtime)

    @hook_config(can_jump_to=["end"])
    def after_model(
        self,
        state: AgentState[Any],
        runtime: Runtime[Any],
    ) -> dict[str, Any] | None:
        del runtime
        messages = state.get("messages") or []
        if not messages:
            return None
        latest = messages[-1]
        if not isinstance(latest, AIMessage) or not latest.tool_calls:
            return None

        thread_id = _thread_id()
        window = self._windows.setdefault(thread_id, deque(maxlen=self._threshold))
        for raw_call in latest.tool_calls:
            call = _coerce_tool_call(raw_call)
            name = call.get("name")
            if not isinstance(name, str):
                continue
            window.append(_tool_call_signature(name=name, args=call.get("args", {})))
            if len(window) == self._threshold and len(set(window)) == 1:
                logger.warning(
                    "Stopping repeated tool-call loop for thread %s after %s identical calls",
                    thread_id,
                    self._threshold,
                )
                self._windows.pop(thread_id, None)
                stopped_message = latest.model_copy(
                    update={
                        "content": REPEATED_TOOL_CALL_STOP_MESSAGE,
                        "tool_calls": [],
                        "invalid_tool_calls": [],
                    }
                )
                return {"jump_to": "end", "messages": [stopped_message]}
        return None

    @hook_config(can_jump_to=["end"])
    async def aafter_model(
        self,
        state: AgentState[Any],
        runtime: Runtime[Any],
    ) -> dict[str, Any] | None:
        return self.after_model(state, runtime)


def _coerce_tool_call(call: Any) -> dict[str, Any]:
    if isinstance(call, dict):
        coerced = dict(call)
    else:
        coerced = {
            "name": getattr(call, "name", None),
            "args": getattr(call, "args", {}),
            "id": getattr(call, "id", None),
        }
    coerced.setdefault("args", {})
    coerced.setdefault("type", "tool_call")
    return coerced


def _visible_model_tools(
    tools: list[BaseTool | dict[str, Any]],
) -> list[BaseTool | dict[str, Any]]:
    # LangChain's ModelRequest may contain provider-native dict tools. This app
    # registers only BaseTool instances; dict handling stays at this boundary.
    return [
        tool_like
        for tool_like in tools
        if _model_tool_name(tool_like) not in SAFETY_TOOL_NAMES
    ]


def _model_tool_name(tool_like: BaseTool | dict[str, Any]) -> str | None:
    if isinstance(tool_like, BaseTool):
        return tool_like.name

    # Provider-native dict schemas are possible only on ModelRequest.tools.
    name = tool_like.get("name")
    if isinstance(name, str) and name:
        return name

    function = tool_like.get("function")
    if isinstance(function, dict):
        name = function.get("name")
        if isinstance(name, str) and name:
            return name

    return None


def _normalize_tool_name(name: str) -> str:
    normalized = re.sub(r"[\s-]+", "_", name.strip().lower())
    normalized = re.sub(r"_+", "_", normalized)
    return normalized.strip("_")


def _invalid_tool_args(
    *,
    original_name: Any,
    registered_tool_names: set[str],
) -> dict[str, str]:
    tool = original_name if isinstance(original_name, str) else str(original_name)
    available = ", ".join(
        sorted(name for name in registered_tool_names if name not in SAFETY_TOOL_NAMES)
    )
    return {
        "tool": tool,
        "error": (
            f"Tool name '{tool}' is not registered. Available tools: {available}."
        ),
    }


def _tool_call_signature(*, name: str, args: Any) -> str:
    try:
        canonical_args = json.dumps(args, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        canonical_args = repr(args)
    return f"{name}:{canonical_args}"


def _thread_id() -> str:
    try:
        config = get_config()
    except RuntimeError:
        return "no_thread"
    except Exception:
        logger.debug("Could not read LangGraph config for tool-call safety")
        return "no_thread"
    if not isinstance(config, dict):
        return "no_thread"
    configurable = config.get("configurable") or {}
    thread_id = (
        configurable.get("thread_id") if isinstance(configurable, dict) else None
    )
    return str(thread_id) if thread_id is not None else "no_thread"


__all__ = [
    "ChatAgentMiddleware",
    "SAFETY_TOOL_NAMES",
    "HideSafetyToolsMiddleware",
    "PatchToolCallsMiddleware",
    "RepeatedToolCallMiddleware",
    "ToolCallNameRepairMiddleware",
    "build_tool_call_safety_middleware",
    "build_tool_call_safety_tools",
]
