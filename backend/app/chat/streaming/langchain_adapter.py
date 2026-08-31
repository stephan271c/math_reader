"""Translate LangChain/LangGraph stream payloads into app-owned stream parts.

The rest of the streaming package consumes only normalized text/reasoning
parts and update messages; tool observations and internal system messages stay
inside the agent runtime boundary.
"""

from __future__ import annotations

import logging
from typing import Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage

logger = logging.getLogger(__name__)

AGENT_RUNTIME_STEP_METADATA_KEY = "langgraph_node"
AGENT_RUNTIME_TOOLS_STEP = "tools"

_TOOL_CONTENT_BLOCK_TYPES = frozenset(
    {
        "invalid_tool_call",
        "server_tool_call",
        "server_tool_call_chunk",
        "server_tool_result",
        "tool_call",
        "tool_call_chunk",
    }
)

__all__ = [
    "AGENT_RUNTIME_STEP_METADATA_KEY",
    "AGENT_RUNTIME_TOOLS_STEP",
    "StreamContentPart",
    "content_parts_from_message_stream_part",
    "content_to_text",
    "messages_from_update",
    "stream_part",
]


class StreamContentPart(TypedDict):
    """Text-like content that can be emitted as UI stream deltas."""

    type: Literal["reasoning", "text"]
    text: str


def stream_part(chunk: Any) -> tuple[str, Any]:
    """Return the LangGraph stream mode and payload from supported chunk shapes."""

    if isinstance(chunk, dict) and "type" in chunk:
        return str(chunk["type"]), chunk.get("data")
    if isinstance(chunk, tuple) and len(chunk) == 2:
        return str(chunk[0]), chunk[1]
    return "", chunk


def messages_from_update(step_update: Any) -> list[BaseMessage]:
    """Extract LangChain messages from one `updates` stream step payload."""

    if isinstance(step_update, BaseMessage):
        return [step_update]
    if not isinstance(step_update, dict):
        return []
    messages = step_update.get("messages", [])
    if isinstance(messages, BaseMessage):
        return [messages]
    if isinstance(messages, list):
        return [message for message in messages if isinstance(message, BaseMessage)]
    return []


def content_parts_from_message_stream_part(
    stream_data: Any,
) -> list[StreamContentPart]:
    """Map one `messages` stream payload to UI-visible content deltas."""

    if not isinstance(stream_data, tuple | list) or not stream_data:
        return []
    message = stream_data[0]
    metadata = stream_data[1] if len(stream_data) > 1 else {}
    if isinstance(metadata, dict) and _is_tool_step_message(metadata):
        return []
    if not isinstance(message, BaseMessage):
        return []
    if isinstance(message, SystemMessage):
        raise RuntimeError("Internal system messages cannot be streamed to the UI.")
    if not isinstance(message, AIMessage):
        return []
    if _message_has_tool_calls(message):
        return []
    content_blocks = getattr(message, "content_blocks", None)
    if isinstance(content_blocks, list):
        # Once LangChain exposes normalized blocks they are authoritative. Falling
        # back after rejecting a block could re-admit its provider-native payload.
        return _content_blocks_to_ui_parts(content_blocks)
    text = content_to_text(message.content)
    return [{"type": "text", "text": text}] if text else []


def _is_tool_step_message(metadata: dict[str, Any]) -> bool:
    # LangChain create_agent streams v2 message chunks with internal runtime
    # metadata; tool-step chunks are observations, not user-visible text.
    return metadata.get(AGENT_RUNTIME_STEP_METADATA_KEY) == AGENT_RUNTIME_TOOLS_STEP


def _content_blocks_to_ui_parts(content_blocks: list[Any]) -> list[StreamContentPart]:
    parts: list[StreamContentPart] = []
    for item in content_blocks:
        if isinstance(item, str):
            parts.append({"type": "text", "text": item})
            continue
        if not isinstance(item, dict):
            logger.warning(
                "Ignoring malformed chat content block of type %s",
                type(item).__name__,
            )
            continue
        block_type = item.get("type")
        block = item
        if block_type == "non_standard":
            value = item.get("value")
            if not isinstance(value, dict):
                logger.warning("Ignoring malformed non-standard chat content block")
                continue
            block = value
            block_type = block.get("type", block_type)

        if block_type in _TOOL_CONTENT_BLOCK_TYPES:
            # Tool lifecycle is mapped from LangGraph updates by tool_parts.py.
            # Content-block copies must not become visible assistant text.
            continue

        if block_type == "text":
            text = block.get("text")
            if isinstance(text, str) and text:
                parts.append({"type": "text", "text": text})
        elif block_type in {"reasoning", "thinking"}:
            text = block.get("reasoning")
            if not isinstance(text, str):
                text = block.get("thinking")
            if not isinstance(text, str):
                text = block.get("text")
            if isinstance(text, str) and text:
                parts.append({"type": "reasoning", "text": text})
        else:
            # Log only the discriminator: provider payloads can contain hidden
            # reasoning, encrypted values, response IDs, or other sensitive data.
            logger.warning(
                "Ignoring unsupported chat content block type %r",
                block_type,
            )
    return parts


def _message_has_tool_calls(message: BaseMessage) -> bool:
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        return True
    tool_call_chunks = getattr(message, "tool_call_chunks", None)
    if tool_call_chunks:
        return True
    return False


def content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""
