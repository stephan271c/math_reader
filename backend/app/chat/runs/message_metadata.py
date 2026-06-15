from __future__ import annotations

import logging
from typing import Any, cast
from uuid import UUID

from app.chat.context.message_metadata_types import ChatMessageMetadata
from app.chat.context.selection_types import (
    SelectionInput,
    selection_input_from_metadata,
)
from app.chat.models import ChatMessage
from app.chat.schemas import ActiveSelectionRequest, ChatEditRequest, ChatRerunRequest
from app.selection_debug_metrics import sanitize_selection_debug_metrics

logger = logging.getLogger("app.chat.runs.service")


SelectionRequestOrInput = ActiveSelectionRequest | SelectionInput


def selection_request_to_input(
    selection: SelectionRequestOrInput | None,
) -> SelectionInput | None:
    if selection is None:
        return None
    if isinstance(selection, ActiveSelectionRequest):
        return selection.to_selection_input()
    return selection


def message_metadata_from_selection(
    selection: SelectionRequestOrInput | None,
) -> ChatMessageMetadata | None:
    selection = selection_without_debug_metrics(selection)
    return {"selection": selection} if selection is not None else None


def selection_without_debug_metrics(
    selection: SelectionRequestOrInput | None,
) -> SelectionInput | None:
    selection = selection_request_to_input(selection)
    if selection is None:
        return None
    clean = dict(selection)
    clean.pop("debug_metrics", None)
    return cast(SelectionInput, clean)


def log_selection_debug_metrics(
    *,
    selection: SelectionRequestOrInput | None,
    thread_id: UUID,
    human_message_id: UUID,
) -> None:
    selection = selection_request_to_input(selection)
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
    payload: ChatEditRequest,
    human_message: ChatMessage,
) -> ChatMessageMetadata | None:
    if "selection" not in payload.model_fields_set:
        return coerce_chat_message_metadata(human_message.metadata_json)
    return message_metadata_from_selection(payload.selection)


def payload_selection_or_message_selection(
    payload: ChatRerunRequest,
    human_message: ChatMessage,
) -> SelectionInput | None:
    if "selection" in payload.model_fields_set:
        return selection_without_debug_metrics(payload.selection)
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
