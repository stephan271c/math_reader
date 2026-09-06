"""Pure, target-aware projection of checkpoint messages for one model call.

The checkpoint remains lossless authority. This module owns only disposable
deep copies passed to a provider adapter and never mutates or persists them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from app.chat.context.rendering import split_attachment_context_from_turn_text

from app.llm_registry.provenance import (
    MODEL_EXECUTION_REF_METADATA_KEY,
    ModelExecutionRef,
    model_execution_ref_from_message,
)


class ModelHistoryLoweringError(ValueError):
    """Raised when checkpoint history cannot form a valid provider request."""


_REASONING_BLOCK_TYPES = frozenset(
    {
        "reasoning",
        "reasoning_content",
        "thinking",
        "redacted_thinking",
    }
)
_TOOL_BLOCK_TYPES = frozenset(
    {
        "tool_call",
        "tool_call_chunk",
        "server_tool_call",
        "server_tool_result",
        "web_search_call",
        "computer_call",
        "code_interpreter_call",
        "function_call",
        "function_call_output",
    }
)
_PORTABLE_TEXT_BLOCK_TYPES = frozenset(
    {
        "text",
        "output_text",
    }
)


def lower_model_history(
    messages: Sequence[AnyMessage],
    *,
    target: ModelExecutionRef,
) -> list[AnyMessage]:
    """Return a detached, provider-compatible request history.

    Compatibility is an adapter protocol fact. Provider and model identities
    deliberately do not participate: two models using the same adapter protocol
    version and effective reasoning mode can reuse that adapter's native history.
    Unknown legacy origins are always lowered conservatively.
    """

    tool_result_origins = _validate_tool_call_sequences(messages)
    lowered: list[AnyMessage] = []
    for index, message in enumerate(messages):
        if (
            isinstance(message, HumanMessage)
            and isinstance(message.content, str)
            and not message.content.strip()
        ):
            previous = messages[index - 1] if index else None
            attachment_context, remaining_context = (
                split_attachment_context_from_turn_text(previous.content)
                if isinstance(previous, SystemMessage)
                and isinstance(previous.content, str)
                else ("", "")
            )
            if not attachment_context:
                raise ModelHistoryLoweringError(
                    "Empty human message has no admitted attachment context."
                )
            # Canonical text remains empty. Providers that require a nonempty
            # human body receive the actual submitted context, never invented
            # user prose. Accounting observes this same lowered request.
            # Keep the detached system message (even when empty) so compaction
            # retains positional identity with the canonical checkpoint history.
            lowered[-1].content = remaining_context
            lowered.append(
                message.model_copy(deep=True, update={"content": attachment_context})
            )
            continue
        if isinstance(message, ToolMessage):
            origin = tool_result_origins[index]
            if origin is not None and model_routes_are_compatible(origin, target):
                lowered.append(message.model_copy(deep=True, update={"artifact": None}))
            else:
                lowered.append(_portable_tool_message(message))
            continue
        if not isinstance(message, AIMessage):
            lowered.append(message.model_copy(deep=True))
            continue
        origin = model_execution_ref_from_message(message)
        if origin is not None and model_routes_are_compatible(origin, target):
            lowered.append(message.model_copy(deep=True))
            continue
        lowered.append(_portable_ai_message(message))
    return lowered


def model_routes_are_compatible(
    origin: ModelExecutionRef,
    target: ModelExecutionRef,
) -> bool:
    """Return whether target adapter-native continuation metadata is reusable."""

    return (
        origin.api_protocol == target.api_protocol
        and origin.compatibility is not None
        and target.compatibility is not None
        and origin.compatibility == target.compatibility
    )


def _portable_ai_message(message: AIMessage) -> AIMessage:
    provenance = message.response_metadata.get(MODEL_EXECUTION_REF_METADATA_KEY)
    response_metadata = (
        {MODEL_EXECUTION_REF_METADATA_KEY: deepcopy(provenance)}
        if provenance is not None
        else {}
    )
    return message.model_copy(
        deep=True,
        update={
            "content": _portable_ai_content(message.content),
            # Provider response/item IDs, signatures, encrypted continuation
            # values, raw tool-call duplicates, and preserved thinking live in
            # these provider-owned containers. Standardized tool_calls below are
            # the sole portable call representation.
            "additional_kwargs": {},
            "response_metadata": response_metadata,
            "usage_metadata": None,
            "invalid_tool_calls": [],
            "tool_calls": deepcopy(message.tool_calls),
        },
    )


def _portable_tool_message(message: ToolMessage) -> ToolMessage:
    return message.model_copy(
        deep=True,
        update={
            "additional_kwargs": {},
            "artifact": None,
            "response_metadata": {},
        },
    )


def _portable_ai_content(content: object) -> str | list[str | dict[str, Any]]:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""

    portable: list[str | dict[str, Any]] = []
    for item in content:
        if isinstance(item, str):
            portable.append(item)
            continue
        if not isinstance(item, Mapping):
            continue
        block: Mapping[object, object] = item
        block_type = block.get("type")
        if block_type == "non_standard":
            wrapped = block.get("value")
            if not isinstance(wrapped, Mapping):
                continue
            block = wrapped
            block_type = block.get("type")
        if isinstance(block_type, str) and block_type in _REASONING_BLOCK_TYPES:
            portable.extend(_portable_reasoning_summary(block))
            continue
        if isinstance(block_type, str) and block_type in _TOOL_BLOCK_TYPES:
            continue
        if block_type in _PORTABLE_TEXT_BLOCK_TYPES:
            text = _block_text(block)
            if text:
                portable.append({"type": "text", "text": text})
    return portable


def _portable_reasoning_summary(
    block: Mapping[object, object],
) -> list[dict[str, str]]:
    """Extract only provider-declared replay-visible summaries, never raw thought."""

    raw_summary = block.get("summary")
    if isinstance(raw_summary, str):
        summaries = [raw_summary]
    elif isinstance(raw_summary, list):
        summaries = [
            text
            for item in raw_summary
            if isinstance(item, Mapping)
            and isinstance((text := item.get("text")), str)
            and text
        ]
    else:
        summaries = []
    if not summaries:
        return []
    return [
        {
            "type": "text",
            "text": "Reasoning summary:\n" + "\n".join(summaries),
        }
    ]


def _block_text(block: Mapping[object, object]) -> str:
    for key in ("text", "content"):
        value = block.get(key)
        if isinstance(value, str):
            return value
    return ""


def _validate_tool_call_sequences(
    messages: Sequence[AnyMessage],
) -> dict[int, ModelExecutionRef | None]:
    pending: dict[str, tuple[str, ModelExecutionRef | None]] = {}
    tool_result_origins: dict[int, ModelExecutionRef | None] = {}
    for index, message in enumerate(messages):
        if isinstance(message, AIMessage):
            if pending:
                raise ModelHistoryLoweringError(
                    f"Assistant message at index {index} follows incomplete tool calls."
                )
            if message.invalid_tool_calls:
                raise ModelHistoryLoweringError(
                    f"Assistant message at index {index} has invalid tool calls."
                )
            origin = model_execution_ref_from_message(message)
            for call in message.tool_calls:
                if not isinstance(call, Mapping):
                    raise ModelHistoryLoweringError(
                        f"Tool call at message index {index} is malformed."
                    )
                call_id = call.get("id")
                name = call.get("name")
                args = call.get("args")
                if not isinstance(call_id, str) or not call_id.strip():
                    raise ModelHistoryLoweringError(
                        f"Tool call at message index {index} has no stable ID."
                    )
                if call_id in pending:
                    raise ModelHistoryLoweringError(
                        f"Tool call ID {call_id!r} is duplicated in one pending group."
                    )
                if not isinstance(name, str) or not name.strip():
                    raise ModelHistoryLoweringError(
                        f"Tool call {call_id!r} has no valid name."
                    )
                if not isinstance(args, Mapping):
                    raise ModelHistoryLoweringError(
                        f"Tool call {call_id!r} arguments are not an object."
                    )
                pending[call_id] = (name, origin)
            continue

        if isinstance(message, ToolMessage):
            call_id = message.tool_call_id
            if not isinstance(call_id, str) or not call_id.strip():
                raise ModelHistoryLoweringError(
                    f"Tool result at message index {index} has no stable call ID."
                )
            expected = pending.pop(call_id, None)
            if expected is None:
                raise ModelHistoryLoweringError(
                    f"Tool result {call_id!r} has no pending tool call."
                )
            expected_name, origin = expected
            if message.name not in {None, "", expected_name}:
                raise ModelHistoryLoweringError(
                    f"Tool result {call_id!r} does not match call {expected_name!r}."
                )
            tool_result_origins[index] = origin
            continue

        if pending:
            raise ModelHistoryLoweringError(
                f"Message at index {index} interrupts incomplete tool calls."
            )
    if pending:
        call_ids = ", ".join(repr(call_id) for call_id in pending)
        raise ModelHistoryLoweringError(
            f"History ends with incomplete tool calls: {call_ids}."
        )
    return tool_result_origins


__all__ = [
    "ModelHistoryLoweringError",
    "lower_model_history",
    "model_routes_are_compatible",
]
