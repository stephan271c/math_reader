from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Literal, cast
from uuid import UUID

from app.chat.context.message_metadata_types import ChatMessageMetadata
from app.chat.context.selection_types import (
    SelectionInput,
    selection_input_from_metadata,
)
from app.chat.models import ChatMessage
from app.selection_debug_metrics import sanitize_selection_debug_metrics

logger = logging.getLogger("app.chat.runs.service")


@dataclass(frozen=True, slots=True)
class ReplaySelectionState:
    kind: Literal["omitted", "explicit_null", "explicit_selection"]
    selection: SelectionInput | None = None

    def __post_init__(self) -> None:
        if self.kind == "explicit_selection" and self.selection is None:
            raise ValueError("explicit selection state requires a selection")
        if self.kind != "explicit_selection" and self.selection is not None:
            raise ValueError(f"{self.kind} selection state cannot carry a selection")

    @classmethod
    def omitted(cls) -> ReplaySelectionState:
        return cls(kind="omitted")

    @classmethod
    def explicit_null(cls) -> ReplaySelectionState:
        return cls(kind="explicit_null")

    @classmethod
    def explicit_selection(cls, selection: SelectionInput) -> ReplaySelectionState:
        return cls(kind="explicit_selection", selection=selection)


def message_metadata_from_selection(
    selection: SelectionInput | None,
) -> ChatMessageMetadata | None:
    selection = selection_without_debug_metrics(selection)
    return {"selection": selection} if selection is not None else None


def selection_without_debug_metrics(
    selection: SelectionInput | None,
) -> SelectionInput | None:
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
    if selection_state.kind == "omitted":
        return coerce_chat_message_metadata(human_message.metadata_json)
    return message_metadata_from_selection(selection_state.selection)


def payload_selection_or_message_selection(
    *,
    selection_state: ReplaySelectionState,
    human_message: ChatMessage,
) -> SelectionInput | None:
    if selection_state.kind != "omitted":
        return selection_without_debug_metrics(selection_state.selection)
    return selection_without_debug_metrics(message_selection(human_message))


def message_selection(message: ChatMessage) -> SelectionInput | None:
    if not isinstance(message.metadata_json, dict):
        return None
    return metadata_selection(message.metadata_json)


def metadata_selection(metadata_json: dict[str, Any] | None) -> SelectionInput | None:
    if not isinstance(metadata_json, dict):
        return None
    return selection_input_from_metadata(metadata_json.get("selection"))


def coerce_chat_message_metadata(
    metadata_json: dict[str, Any] | None,
) -> ChatMessageMetadata | None:
    if not isinstance(metadata_json, dict):
        return None

    clean: dict[str, Any] = {
        key: value for key, value in metadata_json.items() if key != "selection"
    }
    if "selection" in metadata_json:
        selection = selection_input_from_metadata(metadata_json.get("selection"))
        if selection is not None:
            clean["selection"] = selection
    if not clean:
        return None
    return cast(ChatMessageMetadata, clean)


def message_turn_id(message: ChatMessage) -> UUID | None:
    turn_id = getattr(message, "turn_id", None)
    return UUID(str(turn_id)) if turn_id is not None else None
