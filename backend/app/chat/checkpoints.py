"""Canonical application identity for SQL-selected chat checkpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from pydantic import StrictStr, model_validator

from app.chat.assistant_payloads import AssistantPayload
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage

if TYPE_CHECKING:
    from app.chat.context.assistant_metadata import AssistantMessageMetadata


class CanonicalCheckpointError(RuntimeError):
    """Raised when SQL-selected checkpoint identity or ancestry is invalid."""


class CanonicalCheckpointRef(AssistantPayload):
    """Exact checkpoint identity promoted by one canonical assistant row.

    This single immutable value is used both by runtime checkpoint operations
    and by the canonical assistant-metadata Pydantic boundary.
    """

    checkpoint_id: StrictStr
    turn_id: UUID
    producer_assistant_run_id: UUID

    @model_validator(mode="after")
    def require_nonblank_checkpoint_id(self) -> CanonicalCheckpointRef:
        if not self.checkpoint_id.strip():
            raise ValueError("Canonical checkpoint id must be a nonblank string.")
        return self

    def validate(self) -> None:
        """Recheck instances that may have crossed an unsafe construction seam."""

        if not isinstance(self.checkpoint_id, str) or not self.checkpoint_id.strip():
            raise ValueError("Canonical checkpoint id must be a nonblank string.")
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


def canonical_ref_from_assistant(
    assistant_message: ChatMessage,
    *,
    thread_id: UUID,
) -> CanonicalCheckpointRef:
    """Bind one SQL assistant row to its durable checkpoint reference."""

    metadata = canonical_assistant_metadata(
        assistant_message,
        thread_id=thread_id,
    )
    checkpoint_id = metadata.checkpoint_id
    if checkpoint_id is None:
        raise CanonicalCheckpointError(
            "Canonical assistant checkpoint reference is missing."
        )
    row_turn_id = assistant_message.turn_id
    if row_turn_id is None:
        raise CanonicalCheckpointError("Canonical assistant turn identity is missing.")
    ref = CanonicalCheckpointRef(
        checkpoint_id=checkpoint_id,
        turn_id=row_turn_id,
        producer_assistant_run_id=assistant_message.id,
    )
    ref.validate()
    return ref


def canonical_assistant_metadata(
    assistant_message: ChatMessage,
    *,
    thread_id: UUID,
) -> AssistantMessageMetadata:
    """Hydrate once and bind typed metadata to its owning SQL assistant row."""

    # Local import keeps the neutral checkpoint identity usable by the metadata
    # model without creating a module-import cycle.
    from app.chat.context.assistant_metadata import (
        AssistantMetadataDecodeError,
        assistant_metadata_from_storage,
    )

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
    checkpoint_id = metadata.checkpoint_id
    if checkpoint_id is None:
        raise CanonicalCheckpointError(
            "Canonical assistant checkpoint reference is missing."
        )
    row_turn_id = assistant_message.turn_id
    if row_turn_id is None:
        raise CanonicalCheckpointError("Canonical assistant turn identity is missing.")
    return metadata


__all__ = [
    "CanonicalCheckpointError",
    "CanonicalCheckpointRef",
    "canonical_assistant_metadata",
    "canonical_ref_from_assistant",
]
