"""Read LangGraph checkpoints as chat-turn history markers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any, cast
from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    CheckpointMetadata,
    CheckpointTuple,
    PendingWrite,
)

from app.chat.agent.runtime_config import (
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS,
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

    async def fork_thread_at_assistant_turn(
        self,
        *,
        source_thread_id: UUID,
        target_thread_id: UUID,
        turn_id: UUID,
    ) -> str | None:
        """Copy the target assistant checkpoint and its ancestry to a new thread.

        Checkpoint ids are scoped to LangGraph's thread id. Copying the exact
        parent chain keeps all earlier assistant turns forkable while making
        the selected assistant state the new thread's current pointer.
        """

        target = await self._checkpoint_after_assistant_turn(
            thread_id=source_thread_id,
            turn_id=turn_id,
        )
        if target is None:
            return None

        ancestry = await self._checkpoint_ancestry(
            thread_id=source_thread_id,
            target=target,
        )
        parent_checkpoint_id: str | None = None
        for checkpoint_tuple in ancestry:
            checkpoint_id = _checkpoint_id(checkpoint_tuple)
            if checkpoint_id is None:
                raise KeyError("checkpoint_id")
            metadata_values = deepcopy(dict(checkpoint_tuple.metadata or {}))
            metadata_values[CHAT_THREAD_ID_METADATA_KEY] = str(target_thread_id)
            metadata = cast(CheckpointMetadata, metadata_values)
            config = _checkpoint_put_config(
                thread_id=target_thread_id,
                parent_checkpoint_id=parent_checkpoint_id,
            )
            stored_config = await self.checkpointer.aput(
                config,
                deepcopy(checkpoint_tuple.checkpoint),
                metadata,
                dict(checkpoint_tuple.checkpoint.get("channel_versions", {})),
            )
            await _copy_pending_writes(
                checkpointer=self.checkpointer,
                stored_config=stored_config,
                pending_writes=checkpoint_tuple.pending_writes,
            )
            parent_checkpoint_id = checkpoint_id

        return _checkpoint_id(target)

    async def delete_thread(self, thread_id: UUID) -> None:
        """Delete the namespaced LangGraph checkpoint history for an app thread."""

        await self.checkpointer.adelete_thread(f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}")

    async def _checkpoint_after_assistant_turn(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
    ) -> CheckpointTuple | None:
        # Checkpointers list newest first. This matters when a rerun produced
        # multiple branches with the same persisted app turn id.
        config = pdf_chat_agent_config(str(thread_id))
        async for checkpoint in self.checkpointer.alist(config):
            if _checkpoint_turn_id(checkpoint) != str(turn_id):
                continue
            messages = _messages_from_checkpoint_tuple(checkpoint)
            if messages and isinstance(messages[-1], AIMessage):
                return checkpoint
        return None

    async def _checkpoint_ancestry(
        self,
        *,
        thread_id: UUID,
        target: CheckpointTuple,
    ) -> list[CheckpointTuple]:
        ancestry = [target]
        current = target
        while (parent_checkpoint_id := _parent_checkpoint_id(current)) is not None:
            parent = await self.checkpointer.aget_tuple(
                pdf_chat_agent_config(
                    str(thread_id),
                    checkpoint_id=parent_checkpoint_id,
                )
            )
            if parent is None:
                raise RuntimeError(
                    f"Missing parent checkpoint {parent_checkpoint_id} for thread {thread_id}."
                )
            ancestry.append(parent)
            current = parent
        ancestry.reverse()
        return ancestry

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


def _checkpoint_put_config(
    *,
    thread_id: UUID,
    parent_checkpoint_id: str | None,
) -> RunnableConfig:
    configurable: dict[str, object] = {
        "thread_id": f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}",
        "checkpoint_ns": "",
    }
    if parent_checkpoint_id is not None:
        configurable["checkpoint_id"] = parent_checkpoint_id
    return {"configurable": configurable}


async def _copy_pending_writes(
    *,
    checkpointer: BaseCheckpointSaver,
    stored_config: RunnableConfig,
    pending_writes: Sequence[PendingWrite] | None,
) -> None:
    writes_by_task: dict[str, list[tuple[str, Any]]] = {}
    for task_id, channel, value in pending_writes or ():
        writes_by_task.setdefault(task_id, []).append((channel, deepcopy(value)))
    for task_id, writes in writes_by_task.items():
        await checkpointer.aput_writes(stored_config, writes, task_id)


__all__ = ["PdfChatCheckpointHistory"]
