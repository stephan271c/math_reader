"""Lazy, validated parent traversal for PDF-chat checkpoints."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from uuid import UUID

from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple

from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
    pdf_chat_agent_config,
)
from app.chat.checkpoints import CanonicalCheckpointError, CanonicalCheckpointRef


@dataclass(frozen=True, slots=True)
class ParsedCheckpoint:
    """Validated application identity and parent edge for one saver tuple."""

    value: CheckpointTuple
    ref: CanonicalCheckpointRef
    metadata: Mapping[str, object]
    parent_checkpoint_id: str | None


async def iter_checkpoint_ancestry(
    *,
    checkpointer: BaseCheckpointSaver,
    thread_id: UUID,
    head_checkpoint_id: str,
) -> AsyncIterator[ParsedCheckpoint]:
    """Yield an exact checkpoint and its parents newest-first, stopping at root."""

    current_id = _require_nonblank_string(
        head_checkpoint_id,
        error=CanonicalCheckpointError("Checkpoint id is invalid."),
    )
    seen_checkpoint_ids: set[str] = set()
    while True:
        if current_id in seen_checkpoint_ids:
            raise CanonicalCheckpointError(
                "Canonical checkpoint ancestry contains a cycle."
            )
        seen_checkpoint_ids.add(current_id)
        checkpoint = await checkpointer.aget_tuple(
            pdf_chat_agent_config(str(thread_id), checkpoint_id=current_id)
        )
        if checkpoint is None:
            raise CanonicalCheckpointError(
                f"Missing checkpoint {current_id} for thread {thread_id}."
            )
        parsed = _parse_checkpoint(
            checkpoint,
            thread_id=thread_id,
            expected_checkpoint_id=current_id,
        )
        yield parsed
        if parsed.parent_checkpoint_id is None:
            return
        current_id = parsed.parent_checkpoint_id


def checkpoint_ends_with_ai_message(checkpoint_tuple: CheckpointTuple) -> bool:
    """Return whether strict checkpoint message state ends at an assistant."""

    checkpoint = checkpoint_tuple.checkpoint
    if not isinstance(checkpoint, Mapping):
        raise CanonicalCheckpointError("Checkpoint state is invalid.")
    channel_values = checkpoint.get("channel_values")
    if not isinstance(channel_values, Mapping):
        raise CanonicalCheckpointError("Checkpoint channel values are invalid.")
    messages = channel_values.get("messages")
    if not isinstance(messages, list) or not messages:
        raise CanonicalCheckpointError("Checkpoint messages are invalid.")
    return isinstance(messages[-1], AIMessage)


def _parse_checkpoint(
    checkpoint: CheckpointTuple,
    *,
    thread_id: UUID,
    expected_checkpoint_id: str,
) -> ParsedCheckpoint:
    configurable = checkpoint.config.get("configurable")
    if not isinstance(configurable, Mapping):
        raise CanonicalCheckpointError("Checkpoint config is invalid.")
    expected_thread_key = f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}"
    if configurable.get("thread_id") != expected_thread_key:
        raise CanonicalCheckpointError("Checkpoint ancestry thread is invalid.")
    if configurable.get("checkpoint_ns") != "":
        raise CanonicalCheckpointError("Checkpoint ancestry namespace is invalid.")
    checkpoint_id = _require_nonblank_string(
        configurable.get("checkpoint_id"),
        error=CanonicalCheckpointError("Checkpoint id is invalid."),
    )
    if checkpoint_id != expected_checkpoint_id:
        raise CanonicalCheckpointError("Checkpoint ancestry id is invalid.")

    metadata = checkpoint.metadata
    if not isinstance(metadata, Mapping):
        raise CanonicalCheckpointError("Checkpoint metadata is invalid.")
    if metadata.get(CHAT_THREAD_ID_METADATA_KEY) != str(thread_id):
        raise CanonicalCheckpointError(
            "Checkpoint ancestry application thread is invalid."
        )
    if metadata.get(PDF_CHAT_CHECKPOINT_NS_METADATA_KEY) != PDF_CHAT_CHECKPOINT_NS:
        raise CanonicalCheckpointError(
            "Checkpoint ancestry application namespace is invalid."
        )
    turn_value = _require_nonblank_string(
        metadata.get(CHAT_TURN_ID_METADATA_KEY),
        error=CanonicalCheckpointError("Checkpoint turn id is invalid."),
    )
    producer_value = _require_nonblank_string(
        metadata.get(CHAT_ASSISTANT_RUN_ID_METADATA_KEY),
        error=CanonicalCheckpointError("Checkpoint producer id is invalid."),
    )
    try:
        turn_id = UUID(turn_value)
        producer_id = UUID(producer_value)
    except ValueError as exc:
        raise CanonicalCheckpointError(
            "Checkpoint canonical identity is invalid."
        ) from exc

    parent_checkpoint_id = _parent_checkpoint_id(
        checkpoint,
        expected_thread_key=expected_thread_key,
    )
    return ParsedCheckpoint(
        value=checkpoint,
        ref=CanonicalCheckpointRef(
            checkpoint_id=checkpoint_id,
            turn_id=turn_id,
            producer_assistant_run_id=producer_id,
        ),
        metadata=metadata,
        parent_checkpoint_id=parent_checkpoint_id,
    )


def _parent_checkpoint_id(
    checkpoint: CheckpointTuple,
    *,
    expected_thread_key: str,
) -> str | None:
    parent_config = checkpoint.parent_config
    if parent_config is None:
        return None
    configurable = parent_config.get("configurable")
    if not isinstance(configurable, Mapping):
        raise CanonicalCheckpointError("Checkpoint parent config is invalid.")
    if configurable.get("thread_id") != expected_thread_key:
        raise CanonicalCheckpointError("Checkpoint parent thread is invalid.")
    if configurable.get("checkpoint_ns") != "":
        raise CanonicalCheckpointError("Checkpoint parent namespace is invalid.")
    checkpoint_id = _require_nonblank_string(
        configurable.get("checkpoint_id"),
        error=CanonicalCheckpointError("Checkpoint parent id is invalid."),
    )
    if checkpoint_id == PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID:
        return None
    return checkpoint_id


def _require_nonblank_string(value: object, *, error: Exception) -> str:
    if not isinstance(value, str) or not value.strip():
        raise error
    return value


__all__ = [
    "ParsedCheckpoint",
    "checkpoint_ends_with_ai_message",
    "iter_checkpoint_ancestry",
]
