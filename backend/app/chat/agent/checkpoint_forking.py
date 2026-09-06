"""Copy one SQL-selected checkpoint ancestry prefix into a forked chat."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any, cast
from uuid import UUID

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    PendingWrite,
)

from app.chat.agent.checkpoint_ancestry import (
    ParsedCheckpoint,
    checkpoint_ends_with_ai_message,
    iter_checkpoint_ancestry,
)
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_HUMAN_MESSAGE_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS,
)
from app.chat.checkpoints import CanonicalCheckpointError, CanonicalCheckpointRef
from app.chat.context.rendering import remap_annotation_context_sources


class PdfChatCheckpointForker:
    """Clone exactly one canonical assistant's validated ancestry prefix."""

    def __init__(self, *, checkpointer: BaseCheckpointSaver) -> None:
        self.checkpointer = checkpointer

    async def fork_thread_at_assistant_turn(
        self,
        *,
        source_thread_id: UUID,
        target_thread_id: UUID,
        canonical_ref: CanonicalCheckpointRef,
        message_id_map: Mapping[UUID, UUID],
    ) -> CanonicalCheckpointRef:
        target_producer_id = message_id_map.get(canonical_ref.producer_assistant_run_id)
        if target_producer_id is None:
            raise CanonicalCheckpointError(
                "Canonical checkpoint producer is absent from the fork prefix."
            )

        newest_first = [
            checkpoint
            async for checkpoint in iter_checkpoint_ancestry(
                checkpointer=self.checkpointer,
                thread_id=source_thread_id,
                head_checkpoint_id=canonical_ref.checkpoint_id,
            )
        ]
        if not newest_first:
            raise CanonicalCheckpointError(
                f"Canonical checkpoint {canonical_ref.checkpoint_id} disappeared."
            )
        _validate_selected_head(
            checkpoint=newest_first[0],
            canonical_ref=canonical_ref,
        )

        parent_checkpoint_id: str | None = None
        for checkpoint in reversed(newest_first):
            metadata_values = deepcopy(dict(checkpoint.metadata))
            metadata_values[CHAT_THREAD_ID_METADATA_KEY] = str(target_thread_id)
            if checkpoint.is_turn_input:
                source_human_id = checkpoint.input_human_message_id
                assert source_human_id is not None
                mapped_human_id = message_id_map.get(source_human_id)
                if mapped_human_id is None:
                    raise CanonicalCheckpointError(
                        "Turn input checkpoint human is absent from the fork prefix."
                    )
                metadata_values[CHAT_HUMAN_MESSAGE_ID_METADATA_KEY] = str(
                    mapped_human_id
                )
            else:
                producer_id = checkpoint.producer_assistant_run_id
                assert producer_id is not None
                mapped_producer_id = message_id_map.get(producer_id)
                if mapped_producer_id is None:
                    raise CanonicalCheckpointError(
                        "Checkpoint ancestry producer is absent from the fork prefix."
                    )
                metadata_values[CHAT_ASSISTANT_RUN_ID_METADATA_KEY] = str(
                    mapped_producer_id
                )
            copied_checkpoint = cast(
                Checkpoint,
                _copy_with_remapped_message_ids(
                    checkpoint.value.checkpoint,
                    message_id_map=message_id_map,
                ),
            )
            stored_config = await self.checkpointer.aput(
                _checkpoint_put_config(
                    thread_id=target_thread_id,
                    parent_checkpoint_id=parent_checkpoint_id,
                ),
                copied_checkpoint,
                cast(CheckpointMetadata, metadata_values),
                dict(copied_checkpoint.get("channel_versions", {})),
            )
            stored_configurable = stored_config.get("configurable")
            if not isinstance(stored_configurable, Mapping) or (
                stored_configurable.get("checkpoint_id") != checkpoint.checkpoint_id
            ):
                raise CanonicalCheckpointError(
                    "Copied checkpoint identity changed during storage."
                )
            await _copy_pending_writes(
                checkpointer=self.checkpointer,
                stored_config=stored_config,
                pending_writes=checkpoint.value.pending_writes,
                message_id_map=message_id_map,
            )
            parent_checkpoint_id = checkpoint.checkpoint_id

        return CanonicalCheckpointRef(
            checkpoint_id=canonical_ref.checkpoint_id,
            turn_id=canonical_ref.turn_id,
            producer_assistant_run_id=target_producer_id,
        )


def _validate_selected_head(
    *,
    checkpoint: ParsedCheckpoint,
    canonical_ref: CanonicalCheckpointRef,
) -> None:
    if checkpoint.assistant_ref() != canonical_ref:
        raise CanonicalCheckpointError(
            "Selected fork checkpoint identity is not canonical."
        )
    if not checkpoint_ends_with_ai_message(checkpoint.value):
        raise CanonicalCheckpointError(
            "Canonical checkpoint does not end with an assistant message."
        )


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
    message_id_map: Mapping[UUID, UUID],
) -> None:
    writes_by_task: dict[str, list[tuple[str, Any]]] = {}
    for task_id, channel, value in pending_writes or ():
        writes_by_task.setdefault(task_id, []).append(
            (
                channel,
                _copy_with_remapped_message_ids(
                    value,
                    message_id_map=message_id_map,
                ),
            )
        )
    for task_id, writes in writes_by_task.items():
        await checkpointer.aput_writes(stored_config, writes, task_id)


def _copy_with_remapped_message_ids(
    value: Any,
    *,
    message_id_map: Mapping[UUID, UUID],
) -> Any:
    copied = deepcopy(value)
    _remap_base_message_ids(copied, message_id_map=message_id_map)
    return copied


def _remap_base_message_ids(
    value: object,
    *,
    message_id_map: Mapping[UUID, UUID],
) -> None:
    if isinstance(value, BaseMessage):
        if isinstance(value, SystemMessage) and isinstance(value.content, str):
            value.content = remap_annotation_context_sources(
                value.content, message_id_map
            )
        raw_message_id = value.id
        if raw_message_id is None:
            return
        try:
            source_message_id = UUID(str(raw_message_id))
        except ValueError:
            return
        target_message_id = message_id_map.get(source_message_id)
        if target_message_id is not None:
            value.id = str(target_message_id)
        return
    if isinstance(value, Mapping):
        for child in value.values():
            _remap_base_message_ids(child, message_id_map=message_id_map)
        return
    if isinstance(value, (list, tuple)):
        for child in value:
            _remap_base_message_ids(child, message_id_map=message_id_map)


__all__ = ["PdfChatCheckpointForker"]
