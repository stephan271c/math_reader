"""Safety middleware for model-issued PDF chat tool calls.

The model sees only domain tools. Safety middleware converts classified recoverable
failures, patches interrupted tool-call history, and stops repeated call loops.
"""

from __future__ import annotations

import json
import logging
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from langchain.agents.middleware import (
    AgentState,
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    hook_config,
)
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.config import get_config
from langgraph.runtime import Runtime
from langgraph.types import Overwrite

from pydantic import ValidationError

from app.chat.agent.tool.errors import (
    MAX_MODEL_TOOL_ERROR_CHARS,
    RecoverableToolError,
    bounded_model_tool_error,
)
from app.chat.assistant_payloads import PDF_CHAT_TOOL_INPUT_TYPES

logger = logging.getLogger(__name__)

ChatAgentMiddleware = AgentMiddleware[Any, Any, Any]

PDF_CHAT_MODEL_CALL_RUN_LIMIT = 20
PDF_CHAT_TOOL_CALL_RUN_LIMIT = 100
REPEATED_TOOL_CALL_THRESHOLD = 3
REPEATED_TOOL_CALL_STOP_MESSAGE = (
    "I appear to be repeating the same tool call and cannot make further "
    "progress from the available context. I will stop here rather than loop."
)


def build_tool_call_safety_middleware(
    *,
    model_call_run_limit: int = PDF_CHAT_MODEL_CALL_RUN_LIMIT,
    tool_call_run_limit: int = PDF_CHAT_TOOL_CALL_RUN_LIMIT,
    repeated_tool_call_threshold: int = REPEATED_TOOL_CALL_THRESHOLD,
) -> list[ChatAgentMiddleware]:
    """Return the ordered safety middleware applied around PDF chat tools."""
    middleware: list[ChatAgentMiddleware] = [RecoverableToolErrorMiddleware()]

    _validate_run_limit("model_call_run_limit", model_call_run_limit)
    _validate_run_limit("tool_call_run_limit", tool_call_run_limit)

    middleware.append(
        ModelCallLimitMiddleware(
            run_limit=model_call_run_limit,
            exit_behavior="end",
        )
    )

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
    return middleware


def canonicalize_pdf_chat_tool_calls(message: BaseMessage) -> BaseMessage:
    """Retain only effective arguments for valid application tool calls."""

    if not isinstance(message, AIMessage) or not message.tool_calls:
        return message

    canonical_calls: list[dict[str, Any]] = []
    canonical_args_by_id: dict[str, dict[str, Any]] = {}
    changed = False
    for raw_call in message.tool_calls:
        call = _coerce_tool_call(raw_call)
        tool_name = call.get("name")
        args = call.get("args")
        input_schema = (
            PDF_CHAT_TOOL_INPUT_TYPES.get(tool_name)
            if isinstance(tool_name, str)
            else None
        )
        if input_schema is None or not isinstance(args, dict):
            canonical_calls.append(call)
            continue
        try:
            admitted = input_schema.model_validate(args)
        except ValidationError:
            # Preserve invalid calls verbatim so the corrective tool-error path
            # can describe the provider's actual mistake on the next model turn.
            canonical_calls.append(call)
            continue
        canonical_args = admitted.model_dump(mode="json", exclude_defaults=True)
        canonical_call = {**call, "args": canonical_args}
        canonical_calls.append(canonical_call)
        call_id = canonical_call.get("id")
        if isinstance(call_id, str) and call_id:
            canonical_args_by_id[call_id] = canonical_args
        changed = changed or canonical_call != call

    content, content_changed = _canonicalize_native_tool_call_payload(
        message.content,
        canonical_args_by_id=canonical_args_by_id,
    )
    additional_kwargs, kwargs_changed = _canonicalize_native_tool_call_payload(
        message.additional_kwargs,
        canonical_args_by_id=canonical_args_by_id,
    )
    if not (changed or content_changed or kwargs_changed):
        return message
    return message.model_copy(
        deep=True,
        update={
            "tool_calls": canonical_calls,
            "content": content,
            "additional_kwargs": additional_kwargs,
        },
    )


def _canonicalize_native_tool_call_payload(
    value: Any,
    *,
    canonical_args_by_id: Mapping[str, dict[str, Any]],
) -> tuple[Any, bool]:
    if not canonical_args_by_id:
        return value, False
    if isinstance(value, list):
        normalized_items: list[Any] = []
        changed = False
        for item in value:
            normalized_item, item_changed = _canonicalize_native_tool_call_payload(
                item,
                canonical_args_by_id=canonical_args_by_id,
            )
            normalized_items.append(normalized_item)
            changed = changed or item_changed
        return normalized_items, changed
    if not isinstance(value, dict):
        return value, False

    normalized: dict[str, Any] = {}
    changed = False
    for key, item in value.items():
        normalized_item, item_changed = _canonicalize_native_tool_call_payload(
            item,
            canonical_args_by_id=canonical_args_by_id,
        )
        normalized[key] = normalized_item
        changed = changed or item_changed

    call_id = normalized.get("call_id") or normalized.get("id")
    canonical_args = (
        canonical_args_by_id.get(call_id) if isinstance(call_id, str) else None
    )
    if canonical_args is None:
        return normalized, changed

    canonical_json = json.dumps(
        canonical_args,
        sort_keys=True,
        separators=(",", ":"),
    )
    for key, canonical_value in (
        ("arguments", canonical_json),
        ("args", canonical_args),
        ("input", canonical_args),
    ):
        if key in normalized and normalized[key] != canonical_value:
            normalized[key] = canonical_value
            changed = True
    function = normalized.get("function")
    if isinstance(function, dict) and "arguments" in function:
        if function["arguments"] != canonical_json:
            normalized["function"] = {**function, "arguments": canonical_json}
            changed = True
    return normalized, changed


class RecoverableToolErrorMiddleware(AgentMiddleware[AgentState[Any], Any, Any]):
    """Validate PDF-tool calls and return only classified failures to the model."""

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage],
    ) -> ToolMessage:
        if request.tool is None:
            return _unknown_tool_error_message(request)
        validation_error = _pdf_tool_validation_error(request)
        if validation_error is not None:
            return validation_error
        try:
            return handler(request)
        except RecoverableToolError as exc:
            return _recoverable_error_message(request, exc)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage]],
    ) -> ToolMessage:
        if request.tool is None:
            return _unknown_tool_error_message(request)
        validation_error = _pdf_tool_validation_error(request)
        if validation_error is not None:
            return validation_error
        try:
            return await handler(request)
        except RecoverableToolError as exc:
            return _recoverable_error_message(request, exc)


def _pdf_tool_validation_error(request: ToolCallRequest) -> ToolMessage | None:
    tool_name = request.tool_call["name"]
    input_schema = PDF_CHAT_TOOL_INPUT_TYPES.get(tool_name)
    if input_schema is None:
        return None
    try:
        input_schema.model_validate(request.tool_call.get("args", {}))
    except ValidationError as exc:
        logger.info(
            "Rejected invalid PDF chat tool arguments for %s (%d validation errors)",
            tool_name,
            exc.error_count(),
        )
        if tool_name == "read_source":
            fields = {error["loc"][0] for error in exc.errors() if error["loc"]}
            if fields & {"offset", "limit"}:
                guidance = "Use a one-based offset >= 1 and limit from 1 to 2000, or restart at offset 1."
            else:
                guidance = "Copy the matching source/reference pair from document context, listing, or search; remove unknown fields."
            return _error_tool_message(
                request, f"Invalid read_source arguments. {guidance}"
            )
        return _error_tool_message(
            request,
            (
                f"Invalid arguments for {tool_name}. Check its schema, remove unknown "
                "fields, and retry with all required fields and valid values."
            ),
        )
    return None


def _recoverable_error_message(
    request: ToolCallRequest,
    error: RecoverableToolError,
) -> ToolMessage:
    logger.info(
        "PDF chat tool %s returned a recoverable %s",
        request.tool_call["name"],
        type(error).__name__,
    )
    return _error_tool_message(request, str(error))


def _unknown_tool_error_message(request: ToolCallRequest) -> ToolMessage:
    context: object = request.runtime.context
    raw_names: object = (
        context.get("authorizedModelToolNames")
        if isinstance(context, Mapping)
        else None
    )
    if not isinstance(raw_names, tuple) or not all(
        isinstance(name, str) and name for name in raw_names
    ):
        raise RuntimeError(
            "Unknown-tool recovery requires the authorized model-tool snapshot."
        )
    prefix = "Unknown tool. Use: "
    suffix = "."
    listed_names: list[str] = []
    for name in raw_names:
        candidate = ", ".join((*listed_names, name))
        if len(prefix) + len(candidate) + len(suffix) > MAX_MODEL_TOOL_ERROR_CHARS:
            break
        listed_names.append(name)
    guidance = (
        f"{prefix}{', '.join(listed_names)}{suffix}"
        if listed_names
        else "Unknown tool. Use a currently available tool."
    )
    return _error_tool_message(request, guidance)


def _error_tool_message(request: ToolCallRequest, message: str) -> ToolMessage:
    return ToolMessage(
        content=bounded_model_tool_error(message),
        name=request.tool_call["name"],
        tool_call_id=request.tool_call["id"],
        status="error",
    )


def _validate_run_limit(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be at least 1.")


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


def _tool_call_signature(*, name: str, args: Any) -> str:
    try:
        canonical_args = json.dumps(args, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        canonical_args = repr(args)
    return f"{name}:{canonical_args}"


def _thread_id() -> str:
    try:
        config = get_config()
    except RuntimeError as exc:
        raise RuntimeError(
            "Repeated tool-call safety requires an active LangGraph run config."
        ) from exc
    if not isinstance(config, Mapping):
        raise RuntimeError("LangGraph run config must be a mapping.")
    configurable = config.get("configurable")
    if not isinstance(configurable, Mapping):
        raise RuntimeError("LangGraph run config requires configurable mapping.")
    thread_id = configurable.get("thread_id")
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise RuntimeError("LangGraph run config requires a nonblank thread_id.")
    return thread_id


__all__ = [
    "ChatAgentMiddleware",
    "PatchToolCallsMiddleware",
    "RecoverableToolErrorMiddleware",
    "RepeatedToolCallMiddleware",
    "build_tool_call_safety_middleware",
    "canonicalize_pdf_chat_tool_calls",
]
