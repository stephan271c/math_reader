"""Human-message metadata helpers for selections and replay semantics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
from typing import Any, cast
from uuid import UUID

from app.chat.context.message_metadata_types import ChatMessageMetadata
from app.chat.context.selection_types import (
    SelectionInput,
    selection_input_from_metadata,
)
from app.chat.models import ChatMessage
from app.selection.debug_metrics import sanitize_selection_debug_metrics

logger = logging.getLogger("app.chat.runs.service")


class ChatSelectionMetadataInvalidError(RuntimeError):
    """Raised when persisted human-message selection metadata is malformed."""

    pass


class ReplaySelectionKind(Enum):
    """Payload selection states that must stay distinct during replay."""

    OMITTED = "omitted"
    EXPLICIT_NULL = "explicit_null"
    EXPLICIT_SELECTION = "explicit_selection"


@dataclass(frozen=True, slots=True)
class ReplaySelectionState:
    """Validated selection intent for rerun/edit requests.

    Omitted reuses stored message metadata, explicit null clears the selection,
    and explicit selection replaces it.
    """

    kind: ReplaySelectionKind
    selection: SelectionInput | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ReplaySelectionKind):
            raise ValueError(f"unknown replay selection state: {self.kind!r}")
        if (
            self.kind is ReplaySelectionKind.EXPLICIT_SELECTION
            and self.selection is None
        ):
            raise ValueError("explicit selection state requires a selection")
        if (
            self.kind is not ReplaySelectionKind.EXPLICIT_SELECTION
            and self.selection is not None
        ):
            raise ValueError(
                f"{self.kind.value} selection state cannot carry a selection"
            )

    @classmethod
    def omitted(cls) -> ReplaySelectionState:
        return cls(kind=ReplaySelectionKind.OMITTED)

    @classmethod
    def explicit_null(cls) -> ReplaySelectionState:
        return cls(kind=ReplaySelectionKind.EXPLICIT_NULL)

    @classmethod
    def explicit_selection(cls, selection: SelectionInput) -> ReplaySelectionState:
        return cls(kind=ReplaySelectionKind.EXPLICIT_SELECTION, selection=selection)


def message_metadata_from_selection(
    selection: SelectionInput | None,
) -> ChatMessageMetadata | None:
    """Persist human-message selection metadata without observability details."""

    selection = selection_without_debug_metrics(selection)
    return {"selection": selection} if selection is not None else None


def selection_without_debug_metrics(
    selection: SelectionInput | None,
) -> SelectionInput | None:
    """Strip selection debug metrics before storing or replaying metadata."""

    if selection is None:
        return None
    clean = dict(selection)
    clean.pop("debug_metrics", None)
    return cast(SelectionInput, clean)


def log_selection_debug_metrics(
    *,
    selection: SelectionInput | None,
    thread_id: UUID,
    human_message_id: UUID,
) -> None:
    """Emit sanitized selection metrics separately from persisted metadata."""

    if selection is None:
        return
    metrics = sanitize_selection_debug_metrics(selection.get("debug_metrics"))
    if metrics is None:
        return
    payload = {
        "thread_id": str(thread_id),
        "human_message_id": str(human_message_id),
        "document_id": selection.get("document_id"),
        "metrics": metrics,
    }
    logger.info("selection_debug_metrics", extra={"selection_debug_metrics": payload})


def edited_message_metadata(
    *,
    selection_state: ReplaySelectionState,
    human_message: ChatMessage,
) -> ChatMessageMetadata | None:
    """Apply replay selection intent to the metadata for an edited message."""

    if selection_state.kind is ReplaySelectionKind.OMITTED:
        return coerce_chat_message_metadata(human_message.metadata_json)
    if selection_state.kind is ReplaySelectionKind.EXPLICIT_NULL:
        return message_metadata_from_selection(None)
    if selection_state.kind is ReplaySelectionKind.EXPLICIT_SELECTION:
        return message_metadata_from_selection(selection_state.selection)
    raise AssertionError(
        f"unreachable replay selection state: {selection_state.kind!r}"
    )


def payload_selection_or_message_selection(
    *,
    selection_state: ReplaySelectionState,
    human_message: ChatMessage,
) -> SelectionInput | None:
    """Choose the selection that should be used to build replay turn context."""

    if selection_state.kind is ReplaySelectionKind.OMITTED:
        return selection_without_debug_metrics(stored_message_selection(human_message))
    if selection_state.kind is ReplaySelectionKind.EXPLICIT_NULL:
        return selection_without_debug_metrics(None)
    if selection_state.kind is ReplaySelectionKind.EXPLICIT_SELECTION:
        return selection_without_debug_metrics(selection_state.selection)
    raise AssertionError(
        f"unreachable replay selection state: {selection_state.kind!r}"
    )


def stored_message_selection(message: ChatMessage) -> SelectionInput | None:
    """Return stored selection metadata, failing loudly if it is malformed."""

    if not isinstance(message.metadata_json, dict):
        return None
    if "selection" not in message.metadata_json:
        return None
    return _required_stored_selection(message.metadata_json.get("selection"))


def coerce_chat_message_metadata(
    metadata_json: dict[str, Any] | None,
) -> ChatMessageMetadata | None:
    """Preserve message metadata while revalidating the selection subpayload."""

    if not isinstance(metadata_json, dict):
        return None

    clean: dict[str, Any] = {
        key: value for key, value in metadata_json.items() if key != "selection"
    }
    if "selection" in metadata_json:
        clean["selection"] = _required_stored_selection(metadata_json.get("selection"))
    if not clean:
        return None
    return cast(ChatMessageMetadata, clean)


def _required_stored_selection(value: object) -> SelectionInput:
    selection = selection_input_from_metadata(value)
    if selection is None:
        raise ChatSelectionMetadataInvalidError(
            "Stored chat message selection metadata is malformed."
        )
    return selection


def message_turn_id(message: ChatMessage) -> UUID | None:
    turn_id = getattr(message, "turn_id", None)
    return UUID(str(turn_id)) if turn_id is not None else None
