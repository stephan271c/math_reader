from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

from app.chat.context.events.registry import (
    coerce_generated_context_metadata,
    context_event_order,
)
from app.chat.context.generated_metadata import GeneratedContextMetadata
from app.chat.enums import ChatMessageRole

if TYPE_CHECKING:
    from app.chat.models import ChatMessage


@dataclass(frozen=True, slots=True)
class GeneratedContextRecord:
    event: str | None
    human_message_id: UUID | None
    payload: dict[str, Any]

    @classmethod
    def from_message(cls, message: "ChatMessage") -> "GeneratedContextRecord | None":
        if message.role != ChatMessageRole.context:
            return None
        if getattr(message, "is_generated_context", False) is not True:
            return None

        return cls(
            event=_projected_event(message),
            human_message_id=_projected_human_message_id(message),
            payload=_message_metadata(message),
        )

    def to_generated_context_metadata(self) -> GeneratedContextMetadata | None:
        return coerce_generated_context_metadata(self.event, self.payload)

    def projected_columns(self) -> dict[str, object | None]:
        return {
            "is_generated_context": True,
            "context_event": self.event,
            "context_human_message_id": self.human_message_id,
        }

    def human_message_id_str(self) -> str | None:
        if self.human_message_id is None:
            return None
        return str(self.human_message_id)


def generated_context_human_message_id(message: "ChatMessage") -> str | None:
    record = GeneratedContextRecord.from_message(message)
    return record.human_message_id_str() if record is not None else None


def is_generated_context_message(message: "ChatMessage") -> bool:
    return GeneratedContextRecord.from_message(message) is not None


def context_event(message: "ChatMessage") -> str | None:
    record = GeneratedContextRecord.from_message(message)
    return record.event if record is not None else None


def generated_context_record_sort_key(message: "ChatMessage") -> tuple[int, str]:
    event = context_event(message)
    return (context_event_order(event), str(message.id))


def _message_metadata(message: "ChatMessage") -> dict[str, Any]:
    metadata = message.metadata_json
    return dict(metadata) if isinstance(metadata, dict) else {}


def _projected_event(message: "ChatMessage") -> str | None:
    event = getattr(message, "context_event", None)
    return event if isinstance(event, str) else None


def _projected_human_message_id(message: "ChatMessage") -> UUID | None:
    return _parse_uuid(getattr(message, "context_human_message_id", None))


def _parse_uuid(value: object) -> UUID | None:
    if isinstance(value, UUID):
        return value
    if value is None:
        return None
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        return None
