"""Read LangGraph checkpoints as chat-turn history markers."""

from __future__ import annotations

from collections.abc import Mapping
from uuid import UUID

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple

from app.chat.agent.runtime_config import (
    CHAT_TURN_ID_METADATA_KEY,
    pdf_chat_agent_config,
)


class PdfChatCheckpointHistory:
    """Adapter for locating replay checkpoints around app chat turns.

    LangGraph stores snapshots under runtime config; this exposes only the
    chat-turn-relative checkpoint ids routes need for replay and rewind.
    """

    def __init__(self, *, checkpointer: BaseCheckpointSaver) -> None:
        self.checkpointer = checkpointer

    async def checkpoint_after_human_turn(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
    ) -> str | None:
        """Return the checkpoint id persisted immediately after the human turn."""
        for checkpoint in await self._checkpoints_oldest_first(thread_id):
            if _checkpoint_turn_id(checkpoint) != str(turn_id):
                continue

            messages = _messages_from_checkpoint_tuple(checkpoint)
            if messages and isinstance(messages[-1], HumanMessage):
                return _checkpoint_id(checkpoint)

        return None

    async def checkpoint_before_turn(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
    ) -> str | None:
        """Return the checkpoint id that replays from before the given turn."""
        for checkpoint in await self._checkpoints_oldest_first(thread_id):
            checkpoint_id = _checkpoint_id(checkpoint)
            checkpoint_turn_id = _checkpoint_turn_id(checkpoint)
            if checkpoint_turn_id == str(turn_id):
                parent_checkpoint_id = _parent_checkpoint_id(checkpoint)
                if parent_checkpoint_id is not None:
                    return parent_checkpoint_id
                if not _messages_from_checkpoint_tuple(checkpoint):
                    return checkpoint_id
                return None

        return None

    async def _checkpoints_oldest_first(self, thread_id: UUID) -> list[CheckpointTuple]:
        config = pdf_chat_agent_config(str(thread_id))
        checkpoints = [item async for item in self.checkpointer.alist(config)]
        checkpoints.reverse()
        return checkpoints


def _messages_from_checkpoint_tuple(
    checkpoint_tuple: CheckpointTuple,
) -> list[BaseMessage]:
    channel_values = checkpoint_tuple.checkpoint.get("channel_values", {})
    messages = channel_values.get("messages", [])
    if isinstance(messages, BaseMessage):
        return [messages]
    if isinstance(messages, list):
        return [message for message in messages if isinstance(message, BaseMessage)]
    return []


def _checkpoint_id(checkpoint: CheckpointTuple) -> str | None:
    checkpoint_id = _checkpoint_configurable(checkpoint).get("checkpoint_id")
    return str(checkpoint_id) if checkpoint_id else None


def _parent_checkpoint_id(checkpoint: CheckpointTuple) -> str | None:
    parent_config = checkpoint.parent_config
    if parent_config is None:
        return None
    configurable = parent_config.get("configurable")
    if not isinstance(configurable, Mapping):
        raise KeyError("configurable")
    checkpoint_id = configurable.get("checkpoint_id")
    return str(checkpoint_id) if checkpoint_id else None


def _checkpoint_configurable(checkpoint: CheckpointTuple) -> Mapping[str, object]:
    configurable = checkpoint.config.get("configurable")
    if not isinstance(configurable, Mapping):
        raise KeyError("configurable")
    return configurable


def _checkpoint_turn_id(checkpoint: CheckpointTuple) -> str | None:
    metadata = checkpoint.metadata or {}
    value = metadata.get(CHAT_TURN_ID_METADATA_KEY)
    return str(value) if value else None


__all__ = ["PdfChatCheckpointHistory"]
