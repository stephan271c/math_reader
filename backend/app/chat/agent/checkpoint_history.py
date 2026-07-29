"""Read LangGraph checkpoints as chat-turn history markers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    PendingWrite,
)

from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
    pdf_chat_agent_config,
)
from app.chat.context.assistant_metadata import (
    AssistantMessageMetadata,
    AssistantMetadataDecodeError,
    assistant_metadata_from_storage,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage


class CanonicalCheckpointError(RuntimeError):
    """Raised when SQL-selected checkpoint ancestry is absent or invalid."""


def require_nonblank_string(value: object, *, error: Exception) -> str:
    """Return a strict nonblank string or raise the caller's boundary error."""

    if not isinstance(value, str) or not value.strip():
        raise error
    return value


@dataclass(frozen=True, slots=True)
class CanonicalCheckpointRef:
    """Exact checkpoint identity promoted by one canonical assistant row."""

    checkpoint_id: str
    turn_id: UUID
    producer_assistant_run_id: UUID

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Enforce the typed checkpoint identity contract at runtime."""

        require_nonblank_string(
            self.checkpoint_id,
            error=ValueError("Canonical checkpoint id must be a nonblank string."),
        )
        if not isinstance(self.turn_id, UUID):
            raise TypeError("Canonical checkpoint turn id must be a UUID.")
        if not isinstance(self.producer_assistant_run_id, UUID):
            raise TypeError("Canonical checkpoint producer id must be a UUID.")

    def to_metadata(self) -> dict[str, str]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "turn_id": str(self.turn_id),
            "producer_assistant_run_id": str(self.producer_assistant_run_id),
        }


class PdfChatCheckpointHistory:
    """Adapter for locating replay checkpoints around app chat turns.

    LangGraph stores snapshots under runtime config; this exposes only the
    chat-turn-relative checkpoint ids routes need for replay and rewind.
    """

    def __init__(self, *, checkpointer: BaseCheckpointSaver) -> None:
        self.checkpointer = checkpointer

    async def canonical_ref_for_completed_assistant(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        assistant_run_id: UUID,
    ) -> CanonicalCheckpointRef:
        """Build a reference only for an exact, valid AI-ending checkpoint."""

        checkpoint = await self._checkpoint_after_assistant_turn(
            thread_id=thread_id,
            turn_id=turn_id,
            assistant_run_id=assistant_run_id,
        )
        if checkpoint is None:
            raise CanonicalCheckpointError(
                "The completed assistant checkpoint is unavailable."
            )
        checkpoint_id = _required_checkpoint_id(checkpoint)
        ref = CanonicalCheckpointRef(
            checkpoint_id=checkpoint_id,
            turn_id=turn_id,
            producer_assistant_run_id=assistant_run_id,
        )
        self._validate_checkpoint_tuple(
            thread_id=thread_id,
            ref=ref,
            checkpoint=checkpoint,
        )
        return ref

    async def resolve_canonical_head(
        self,
        *,
        thread_id: UUID,
        assistant_message: ChatMessage,
    ) -> CanonicalCheckpointRef:
        """Read and validate the checkpoint selected by a canonical SQL assistant."""

        ref, _checkpoint = await self._load_canonical_head(
            thread_id=thread_id,
            assistant_message=assistant_message,
        )
        return ref

    def canonical_ref_from_assistant(
        self,
        *,
        thread_id: UUID,
        assistant_message: ChatMessage,
    ) -> CanonicalCheckpointRef:
        """Read the canonical checkpoint identity already validated at SQL write time."""

        return canonical_ref_from_assistant(
            assistant_message,
            thread_id=thread_id,
        )

    async def _load_canonical_head(
        self,
        *,
        thread_id: UUID,
        assistant_message: ChatMessage,
    ) -> tuple[CanonicalCheckpointRef, CheckpointTuple]:
        """Load the validated canonical head for consumers that need its payload."""

        ref = self.canonical_ref_from_assistant(
            thread_id=thread_id,
            assistant_message=assistant_message,
        )
        checkpoint = await self.checkpointer.aget_tuple(
            pdf_chat_agent_config(str(thread_id), checkpoint_id=ref.checkpoint_id)
        )
        if checkpoint is None:
            raise CanonicalCheckpointError(
                f"Canonical checkpoint {ref.checkpoint_id} is unavailable."
            )
        self._validate_checkpoint_tuple(
            thread_id=thread_id,
            ref=ref,
            checkpoint=checkpoint,
        )
        return ref, checkpoint

    async def checkpoint_before_turn(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        canonical_assistant: ChatMessage,
    ) -> CanonicalCheckpointRef | None:
        """Walk one SQL-selected branch to the checkpoint before ``turn_id``."""

        ref, target = await self._load_canonical_head(
            thread_id=thread_id,
            assistant_message=canonical_assistant,
        )
        if ref.turn_id != turn_id:
            raise CanonicalCheckpointError(
                f"Turn {turn_id} is not the canonical checkpoint head."
            )
        return await self._checkpoint_before_turn(
            thread_id=thread_id,
            turn_id=turn_id,
            target=target,
        )

    async def _checkpoint_before_turn(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        target: CheckpointTuple,
    ) -> CanonicalCheckpointRef | None:
        """Walk only the contiguous checkpoint suffix owned by ``turn_id``."""

        current = target
        seen_checkpoint_ids = {_required_checkpoint_id(target)}
        while (
            parent_checkpoint_id := _parent_checkpoint_id(
                current,
                thread_id=thread_id,
            )
        ) is not None:
            if parent_checkpoint_id == PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID:
                return None
            if parent_checkpoint_id in seen_checkpoint_ids:
                raise CanonicalCheckpointError(
                    "Canonical checkpoint ancestry contains a cycle."
                )
            parent = await self.checkpointer.aget_tuple(
                pdf_chat_agent_config(
                    str(thread_id),
                    checkpoint_id=parent_checkpoint_id,
                )
            )
            if parent is None:
                raise CanonicalCheckpointError(
                    f"Missing parent checkpoint {parent_checkpoint_id} for thread {thread_id}."
                )
            _validate_checkpoint_scope(
                parent,
                thread_id=thread_id,
                expected_checkpoint_id=parent_checkpoint_id,
            )
            parent_ref = _canonical_ref_from_checkpoint(parent)
            if parent_ref.turn_id != turn_id:
                if not _checkpoint_ends_with_ai_message(parent):
                    raise CanonicalCheckpointError(
                        "Canonical checkpoint does not end with an assistant message."
                    )
                return parent_ref
            seen_checkpoint_ids.add(parent_checkpoint_id)
            current = parent
        return None

    def _validate_checkpoint_tuple(
        self,
        *,
        thread_id: UUID,
        ref: CanonicalCheckpointRef,
        checkpoint: CheckpointTuple,
    ) -> None:
        configurable = _checkpoint_configurable(checkpoint)
        expected_thread_key = f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}"
        if configurable.get("thread_id") != expected_thread_key:
            raise CanonicalCheckpointError("Canonical checkpoint thread is invalid.")
        if configurable.get("checkpoint_ns") != "":
            raise CanonicalCheckpointError("Canonical checkpoint namespace is invalid.")
        if _required_checkpoint_id(checkpoint) != ref.checkpoint_id:
            raise CanonicalCheckpointError("Canonical checkpoint id is invalid.")
        metadata = _checkpoint_metadata(checkpoint)
        if metadata.get(CHAT_THREAD_ID_METADATA_KEY) != str(thread_id):
            raise CanonicalCheckpointError(
                "Canonical checkpoint application thread is invalid."
            )
        if metadata.get(PDF_CHAT_CHECKPOINT_NS_METADATA_KEY) != PDF_CHAT_CHECKPOINT_NS:
            raise CanonicalCheckpointError("Canonical checkpoint namespace is invalid.")
        if _checkpoint_turn_id(checkpoint) != str(ref.turn_id):
            raise CanonicalCheckpointError("Canonical checkpoint turn is invalid.")
        if _checkpoint_assistant_run_id(checkpoint) != str(
            ref.producer_assistant_run_id
        ):
            raise CanonicalCheckpointError("Canonical checkpoint producer is invalid.")
        if not _checkpoint_ends_with_ai_message(checkpoint):
            raise CanonicalCheckpointError(
                "Canonical checkpoint does not end with an assistant message."
            )

    async def fork_thread_at_assistant_turn(
        self,
        *,
        source_thread_id: UUID,
        target_thread_id: UUID,
        canonical_ref: CanonicalCheckpointRef,
        message_id_map: Mapping[UUID, UUID],
    ) -> CanonicalCheckpointRef:
        """Copy the target assistant checkpoint and its ancestry to a new thread.

        Checkpoint ids are scoped to LangGraph's thread id. Copying the exact
        parent chain keeps all earlier assistant turns forkable while making
        the selected assistant state the new thread's current pointer.
        """

        canonical_ref.validate()
        target_producer_id = message_id_map.get(canonical_ref.producer_assistant_run_id)
        if target_producer_id is None:
            raise CanonicalCheckpointError(
                "Canonical checkpoint producer is absent from the fork prefix."
            )
        target = await self.checkpointer.aget_tuple(
            pdf_chat_agent_config(
                str(source_thread_id),
                checkpoint_id=canonical_ref.checkpoint_id,
            )
        )
        if target is None:
            raise CanonicalCheckpointError(
                f"Canonical checkpoint {canonical_ref.checkpoint_id} disappeared."
            )
        self._validate_checkpoint_tuple(
            thread_id=source_thread_id,
            ref=canonical_ref,
            checkpoint=target,
        )

        ancestry = await self._checkpoint_ancestry(
            thread_id=source_thread_id,
            target=target,
        )
        parent_checkpoint_id: str | None = None
        for checkpoint_tuple in ancestry:
            checkpoint_id = _checkpoint_id(checkpoint_tuple)
            if checkpoint_id is None:
                raise CanonicalCheckpointError("Checkpoint ancestry id is missing.")
            checkpoint_ref = _canonical_ref_from_checkpoint(checkpoint_tuple)
            mapped_producer_id = message_id_map.get(
                checkpoint_ref.producer_assistant_run_id
            )
            if mapped_producer_id is None:
                raise CanonicalCheckpointError(
                    "Checkpoint ancestry producer is absent from the fork prefix."
                )
            metadata_values = deepcopy(dict(checkpoint_tuple.metadata or {}))
            metadata_values[CHAT_THREAD_ID_METADATA_KEY] = str(target_thread_id)
            metadata_values[CHAT_ASSISTANT_RUN_ID_METADATA_KEY] = str(
                mapped_producer_id
            )
            metadata = cast(CheckpointMetadata, metadata_values)
            config = _checkpoint_put_config(
                thread_id=target_thread_id,
                parent_checkpoint_id=parent_checkpoint_id,
            )
            copied_checkpoint = cast(
                Checkpoint,
                _copy_with_remapped_message_ids(
                    checkpoint_tuple.checkpoint,
                    message_id_map=message_id_map,
                ),
            )
            stored_config = await self.checkpointer.aput(
                config,
                copied_checkpoint,
                metadata,
                dict(copied_checkpoint.get("channel_versions", {})),
            )
            stored_configurable = stored_config.get("configurable")
            if not isinstance(stored_configurable, Mapping) or (
                stored_configurable.get("checkpoint_id") != checkpoint_id
            ):
                raise CanonicalCheckpointError(
                    "Copied checkpoint identity changed during storage."
                )
            await _copy_pending_writes(
                checkpointer=self.checkpointer,
                stored_config=stored_config,
                pending_writes=checkpoint_tuple.pending_writes,
                message_id_map=message_id_map,
            )
            parent_checkpoint_id = checkpoint_id

        return CanonicalCheckpointRef(
            checkpoint_id=canonical_ref.checkpoint_id,
            turn_id=canonical_ref.turn_id,
            producer_assistant_run_id=target_producer_id,
        )

    async def delete_thread(self, thread_id: UUID) -> None:
        """Delete the namespaced LangGraph checkpoint history for an app thread."""

        await self.checkpointer.adelete_thread(f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}")

    async def _checkpoint_after_assistant_turn(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        assistant_run_id: UUID,
    ) -> CheckpointTuple | None:
        # Checkpointers list newest first. This matters when regeneration produced
        # multiple branches with the same persisted app turn id.
        config = pdf_chat_agent_config(str(thread_id))
        async for checkpoint in self.checkpointer.alist(config):
            if _checkpoint_turn_id(checkpoint) != str(turn_id):
                continue
            if _checkpoint_assistant_run_id(checkpoint) != str(assistant_run_id):
                continue
            if _checkpoint_ends_with_ai_message(checkpoint):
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
        seen_checkpoint_ids = {_required_checkpoint_id(target)}
        while (
            parent_checkpoint_id := _parent_checkpoint_id(
                current,
                thread_id=thread_id,
            )
        ) is not None:
            if parent_checkpoint_id == PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID:
                break
            if parent_checkpoint_id in seen_checkpoint_ids:
                raise CanonicalCheckpointError(
                    "Canonical checkpoint ancestry contains a cycle."
                )
            parent = await self.checkpointer.aget_tuple(
                pdf_chat_agent_config(
                    str(thread_id),
                    checkpoint_id=parent_checkpoint_id,
                )
            )
            if parent is None:
                raise CanonicalCheckpointError(
                    f"Missing parent checkpoint {parent_checkpoint_id} for thread {thread_id}."
                )
            _validate_checkpoint_scope(
                parent,
                thread_id=thread_id,
                expected_checkpoint_id=parent_checkpoint_id,
            )
            _canonical_ref_from_checkpoint(parent)
            ancestry.append(parent)
            seen_checkpoint_ids.add(parent_checkpoint_id)
            current = parent
        ancestry.reverse()
        return ancestry


def _checkpoint_ends_with_ai_message(checkpoint_tuple: CheckpointTuple) -> bool:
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


def _checkpoint_id(checkpoint: CheckpointTuple) -> str | None:
    checkpoint_id = _checkpoint_configurable(checkpoint).get("checkpoint_id")
    if checkpoint_id is None:
        return None
    return require_nonblank_string(
        checkpoint_id,
        error=CanonicalCheckpointError("Checkpoint id is invalid."),
    )


def _required_checkpoint_id(checkpoint: CheckpointTuple) -> str:
    checkpoint_id = _checkpoint_id(checkpoint)
    if checkpoint_id is None:
        raise CanonicalCheckpointError("Checkpoint id is missing.")
    return checkpoint_id


def _parent_checkpoint_id(
    checkpoint: CheckpointTuple,
    *,
    thread_id: UUID,
) -> str | None:
    parent_config = checkpoint.parent_config
    if parent_config is None:
        return None
    configurable = parent_config.get("configurable")
    if not isinstance(configurable, Mapping):
        raise CanonicalCheckpointError("Checkpoint parent config is invalid.")
    expected_thread_key = f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}"
    if configurable.get("thread_id") != expected_thread_key:
        raise CanonicalCheckpointError("Checkpoint parent thread is invalid.")
    if configurable.get("checkpoint_ns") != "":
        raise CanonicalCheckpointError("Checkpoint parent namespace is invalid.")
    return require_nonblank_string(
        configurable.get("checkpoint_id"),
        error=CanonicalCheckpointError("Checkpoint parent id is invalid."),
    )


def _validate_checkpoint_scope(
    checkpoint: CheckpointTuple,
    *,
    thread_id: UUID,
    expected_checkpoint_id: str,
) -> None:
    configurable = _checkpoint_configurable(checkpoint)
    expected_thread_key = f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}"
    if configurable.get("thread_id") != expected_thread_key:
        raise CanonicalCheckpointError("Checkpoint ancestry thread is invalid.")
    if configurable.get("checkpoint_ns") != "":
        raise CanonicalCheckpointError("Checkpoint ancestry namespace is invalid.")
    if configurable.get("checkpoint_id") != expected_checkpoint_id:
        raise CanonicalCheckpointError("Checkpoint ancestry id is invalid.")
    metadata = _checkpoint_metadata(checkpoint)
    if metadata.get(CHAT_THREAD_ID_METADATA_KEY) != str(thread_id):
        raise CanonicalCheckpointError(
            "Checkpoint ancestry application thread is invalid."
        )
    if metadata.get(PDF_CHAT_CHECKPOINT_NS_METADATA_KEY) != PDF_CHAT_CHECKPOINT_NS:
        raise CanonicalCheckpointError(
            "Checkpoint ancestry application namespace is invalid."
        )


def _checkpoint_configurable(checkpoint: CheckpointTuple) -> Mapping[str, object]:
    configurable = checkpoint.config.get("configurable")
    if not isinstance(configurable, Mapping):
        raise CanonicalCheckpointError("Checkpoint config is invalid.")
    return configurable


def _checkpoint_metadata(checkpoint: CheckpointTuple) -> Mapping[str, object]:
    metadata = checkpoint.metadata
    if not isinstance(metadata, Mapping):
        raise CanonicalCheckpointError("Checkpoint metadata is invalid.")
    return metadata


def _checkpoint_turn_id(checkpoint: CheckpointTuple) -> str | None:
    metadata = _checkpoint_metadata(checkpoint)
    value = metadata.get(CHAT_TURN_ID_METADATA_KEY)
    if value is None:
        return None
    return require_nonblank_string(
        value,
        error=CanonicalCheckpointError("Checkpoint turn id is invalid."),
    )


def _checkpoint_assistant_run_id(checkpoint: CheckpointTuple) -> str | None:
    metadata = _checkpoint_metadata(checkpoint)
    value = metadata.get(CHAT_ASSISTANT_RUN_ID_METADATA_KEY)
    if value is None:
        return None
    return require_nonblank_string(
        value,
        error=CanonicalCheckpointError("Checkpoint producer id is invalid."),
    )


def _canonical_ref_from_checkpoint(
    checkpoint: CheckpointTuple,
) -> CanonicalCheckpointRef:
    """Parse the complete identity carried by a branch predecessor."""

    turn_value = _checkpoint_turn_id(checkpoint)
    producer_value = _checkpoint_assistant_run_id(checkpoint)
    if turn_value is None or producer_value is None:
        raise CanonicalCheckpointError("Checkpoint canonical identity is invalid.")
    try:
        turn_id = UUID(turn_value)
        producer_id = UUID(producer_value)
    except ValueError as exc:
        raise CanonicalCheckpointError(
            "Checkpoint canonical identity is invalid."
        ) from exc
    return CanonicalCheckpointRef(
        checkpoint_id=_required_checkpoint_id(checkpoint),
        turn_id=turn_id,
        producer_assistant_run_id=producer_id,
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
    """Deep-copy checkpoint data and rebind known app-message identities."""

    copied = deepcopy(value)
    _remap_base_message_ids(copied, message_id_map=message_id_map)
    return copied


def _remap_base_message_ids(
    value: object,
    *,
    message_id_map: Mapping[UUID, UUID],
) -> None:
    if isinstance(value, BaseMessage):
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


def canonical_ref_from_assistant(
    assistant_message: ChatMessage,
    *,
    thread_id: UUID,
) -> CanonicalCheckpointRef:
    metadata = canonical_assistant_metadata(
        assistant_message,
        thread_id=thread_id,
    )
    ref = metadata.canonical_checkpoint
    if ref is None:  # guarded by canonical_assistant_metadata
        raise CanonicalCheckpointError(
            "Canonical assistant checkpoint reference is missing."
        )
    return CanonicalCheckpointRef(
        checkpoint_id=ref.checkpoint_id,
        turn_id=ref.turn_id,
        producer_assistant_run_id=ref.producer_assistant_run_id,
    )


def canonical_assistant_metadata(
    assistant_message: ChatMessage,
    *,
    thread_id: UUID,
) -> AssistantMessageMetadata:
    """Hydrate once and bind typed metadata to its owning SQL assistant row."""

    if assistant_message.role != ChatMessageRole.ai:
        raise CanonicalCheckpointError(
            "Canonical checkpoint owner is not an assistant."
        )
    if assistant_message.thread_id != thread_id:
        raise CanonicalCheckpointError("Canonical assistant belongs to another thread.")
    try:
        metadata = assistant_metadata_from_storage(
            assistant_message.metadata_json,
            message_id=assistant_message.id,
        )
    except AssistantMetadataDecodeError as exc:
        raise CanonicalCheckpointError(
            f"Canonical assistant {assistant_message.id} metadata is undecodable."
        ) from exc
    ref = metadata.canonical_checkpoint
    if ref is None:
        raise CanonicalCheckpointError(
            "Canonical assistant checkpoint reference is missing."
        )
    row_turn_id = assistant_message.turn_id
    if row_turn_id is None or row_turn_id != ref.turn_id:
        raise CanonicalCheckpointError(
            "Canonical checkpoint reference does not match its assistant turn."
        )
    if assistant_message.id != ref.producer_assistant_run_id:
        raise CanonicalCheckpointError(
            "Canonical checkpoint producer does not match its assistant."
        )
    CanonicalCheckpointRef(
        checkpoint_id=ref.checkpoint_id,
        turn_id=ref.turn_id,
        producer_assistant_run_id=ref.producer_assistant_run_id,
    )
    return metadata


__all__ = [
    "CanonicalCheckpointError",
    "CanonicalCheckpointRef",
    "PdfChatCheckpointHistory",
    "canonical_assistant_metadata",
    "canonical_ref_from_assistant",
    "require_nonblank_string",
]
