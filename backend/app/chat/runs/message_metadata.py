"""Human-message metadata helpers for selections and replay semantics."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID

from app.chat.context.message_metadata_types import (
    CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION,
    ChatMessageMetadata,
)
from app.chat.context.selection_types import (
    ChatSelectionSnapshot,
    ChatSelectionSnapshotDecodeError,
    chat_selection_snapshots_to_metadata,
    hydrate_chat_selection_snapshots,
)
from app.chat.models import ChatMessage
from app.chat.runs.commands import (
    EditSelectionIntent,
    OmittedEditSelections,
)
from app.chat.schemas import ActiveSelectionRequest
from app.selection.debug_metrics import sanitize_selection_debug_metrics

logger = logging.getLogger("app.chat.runs.service")


class ChatSelectionsMetadataInvalidError(RuntimeError):
    """Raised when persisted human-message metadata cannot hydrate selections."""

    pass


@dataclass(frozen=True, slots=True)
class ResolvedEditSelections:
    """The one immutable selection value retained by an admitted Edit."""

    selections: tuple[ChatSelectionSnapshot, ...]
    selection_was_explicit: bool


def message_metadata_from_selections(
    selections: Sequence[ChatSelectionSnapshot],
) -> ChatMessageMetadata | None:
    """Persist ordered human selections without observability details."""

    return (
        {
            "message_schema_version": CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION,
            "selections": chat_selection_snapshots_to_metadata(selections),
        }
        if selections
        else None
    )


def log_selection_debug_metrics(
    *,
    selections: Sequence[ActiveSelectionRequest],
    thread_id: UUID,
    human_message_id: UUID,
) -> None:
    """Emit sanitized metrics independently for each ordered member."""

    selection_count = len(selections)
    for selection_index, selection in enumerate(selections):
        metrics = sanitize_selection_debug_metrics(selection.debug_metrics)
        if metrics is None:
            continue
        payload = {
            "thread_id": str(thread_id),
            "human_message_id": str(human_message_id),
            "selection_count": selection_count,
            "selection_index": selection_index,
            "document_id": str(selection.document_id),
            "metrics": metrics,
        }
        logger.info(
            "selection_debug_metrics",
            extra={"selection_debug_metrics": payload},
        )


def resolve_edit_selections(
    *,
    selection_intent: EditSelectionIntent[ChatSelectionSnapshot],
    human_message: ChatMessage,
) -> ResolvedEditSelections:
    """Hydrate or admit selections once without serializing the replacement."""

    stored_metadata = _stored_message_metadata(human_message)
    if isinstance(selection_intent, OmittedEditSelections):
        selections = (
            tuple(
                _required_stored_selections(
                    stored_metadata.get("selections"),
                    message_id=human_message.id,
                )
            )
            if stored_metadata is not None and "selections" in stored_metadata
            else ()
        )
    else:
        selections = selection_intent.selections
    return ResolvedEditSelections(
        selections=selections,
        selection_was_explicit=not isinstance(
            selection_intent,
            OmittedEditSelections,
        ),
    )


def stored_message_selections(message: ChatMessage) -> list[ChatSelectionSnapshot]:
    """Return stored selections, failing loudly if a present list is malformed."""

    metadata_json = _stored_message_metadata(message)
    if metadata_json is None:
        return []
    if "selections" not in metadata_json:
        return []
    return _required_stored_selections(
        metadata_json.get("selections"),
        message_id=message.id,
    )


def coerce_chat_message_metadata(
    message: ChatMessage,
) -> ChatMessageMetadata | None:
    """Preserve message metadata while canonically reserializing selections."""

    metadata_json = _stored_message_metadata(message)
    if metadata_json is None:
        return None

    clean: dict[str, Any] = {
        key: value
        for key, value in metadata_json.items()
        if key not in {"selections", "message_schema_version"}
    }
    if "selections" in metadata_json:
        clean["selections"] = chat_selection_snapshots_to_metadata(
            _required_stored_selections(
                metadata_json.get("selections"),
                message_id=message.id,
            )
        )
        clean["message_schema_version"] = CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION
    if not clean:
        return None
    return cast(ChatMessageMetadata, clean)


def _stored_message_metadata(message: ChatMessage) -> dict[str, Any] | None:
    metadata_json = message.metadata_json
    if metadata_json is None:
        return None
    if not isinstance(metadata_json, dict):
        raise ChatSelectionsMetadataInvalidError(
            f"Stored chat message {message.id} metadata must be an object or null."
        )
    return metadata_json


def _required_stored_selections(
    value: object,
    *,
    message_id: UUID,
) -> list[ChatSelectionSnapshot]:
    try:
        return hydrate_chat_selection_snapshots(value, require_non_empty=True)
    except ChatSelectionSnapshotDecodeError as exc:
        raise ChatSelectionsMetadataInvalidError(
            f"Stored chat message {message_id} selections metadata is malformed."
        ) from exc
