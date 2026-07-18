"""Hydrate persisted generated-context rows into one typed snapshot envelope."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import UUID

from app.chat.context.events.registry import context_event_order, is_context_event
from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.generated_snapshots import (
    GeneratedContextSnapshot,
    GeneratedContextSnapshotDecodeError,
    hydrate_generated_context_snapshot,
)
from app.chat.enums import ChatMessageRole

if TYPE_CHECKING:
    from app.chat.models import ChatMessage


class GeneratedContextInvariantError(ValueError):
    """Raised when a persisted generated-context row violates runtime invariants."""


@dataclass(frozen=True, slots=True)
class GeneratedContextRecord:
    """Generated-context row identity plus its sole typed event snapshot."""

    human_message_id: UUID
    snapshot: GeneratedContextSnapshot

    @property
    def event(self) -> ContextEvent:
        return self.snapshot.event

    @classmethod
    def from_message(cls, message: ChatMessage) -> GeneratedContextRecord | None:
        if getattr(message, "is_generated_context", False) is not True:
            return None
        if message.role != ChatMessageRole.context:
            raise _invariant_error(
                message,
                "generated context rows must use context role",
            )

        event = _projected_event(message)
        human_message_id = _projected_human_message_id(message)
        payload = _message_metadata(message)
        try:
            snapshot = hydrate_generated_context_snapshot(event, payload)
        except GeneratedContextSnapshotDecodeError as exc:
            raise _invariant_error(
                message,
                f"generated context metadata is undecodable for event {event!r}",
            ) from exc
        return cls(human_message_id=human_message_id, snapshot=snapshot)


def required_generated_context_record_from_message(
    message: ChatMessage,
) -> GeneratedContextRecord:
    record = GeneratedContextRecord.from_message(message)
    if record is None:
        raise _invariant_error(message, "expected generated context row")
    return record


def generated_context_record_order_key(
    record: GeneratedContextRecord,
    *,
    message_id: object,
) -> tuple[int, str]:
    """Order same-turn context rows by event policy, then row id for stability."""

    return (context_event_order(record.event), str(message_id))


def _message_metadata(message: ChatMessage) -> Mapping[str, object]:
    metadata = message.metadata_json
    if not isinstance(metadata, Mapping):
        raise _invariant_error(message, "generated context metadata must be an object")
    return metadata


def _projected_event(message: ChatMessage) -> ContextEvent:
    event = getattr(message, "context_event", None)
    if not is_context_event(event):
        raise _invariant_error(
            message,
            f"unknown generated context event {event!r}",
        )
    return event


def _projected_human_message_id(message: ChatMessage) -> UUID:
    human_message_id = message.context_human_message_id
    if human_message_id is None:
        raise _invariant_error(
            message,
            "generated context human message id is missing",
        )
    return human_message_id


def _invariant_error(
    message: ChatMessage,
    reason: str,
) -> GeneratedContextInvariantError:
    return GeneratedContextInvariantError(
        f"Malformed generated context message {getattr(message, 'id', None)}: {reason}."
    )
