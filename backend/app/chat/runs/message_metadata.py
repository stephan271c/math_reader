"""Human-message metadata helpers for selections and replay semantics."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
from collections.abc import Sequence
from typing import Any, cast
from uuid import UUID

from app.chat.context.message_metadata_types import ChatMessageMetadata
from app.chat.context.selection_types import (
    ChatSelectionSnapshot,
    ChatSelectionSnapshotDecodeError,
    chat_selection_snapshots_to_metadata,
    hydrate_chat_selection_snapshots,
)
from app.chat.models import ChatMessage
from app.chat.schemas import ActiveSelectionRequest
from app.selection.debug_metrics import sanitize_selection_debug_metrics

logger = logging.getLogger("app.chat.runs.service")


class ChatSelectionsMetadataInvalidError(RuntimeError):
    """Raised when persisted human-message metadata cannot hydrate selections."""

    pass


class EditSelectionCollectionKind(Enum):
    """Collection states that must stay distinct while applying an edit."""

    OMITTED = "omitted"
    EXPLICIT_EMPTY = "explicit_empty"
    EXPLICIT_NONEMPTY = "explicit_nonempty"


@dataclass(frozen=True, slots=True)
class EditSelectionCollectionState:
    """Validated selection-collection intent for edit requests.

    Omitted reuses stored metadata, explicit empty clears the collection, and
    explicit non-empty replaces it.
    """

    kind: EditSelectionCollectionKind
    selections: tuple[ChatSelectionSnapshot, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, EditSelectionCollectionKind):
            raise ValueError(f"unknown edit selection collection state: {self.kind!r}")
        selections = tuple(self.selections)
        object.__setattr__(self, "selections", selections)
        if self.kind is EditSelectionCollectionKind.EXPLICIT_NONEMPTY:
            if not selections:
                raise ValueError("explicit non-empty state requires selections")
        elif selections:
            raise ValueError(
                f"{self.kind.value} selection collection state cannot carry selections"
            )

    @classmethod
    def omitted(cls) -> EditSelectionCollectionState:
        return cls(kind=EditSelectionCollectionKind.OMITTED)

    @classmethod
    def explicit_empty(cls) -> EditSelectionCollectionState:
        return cls(kind=EditSelectionCollectionKind.EXPLICIT_EMPTY)

    @classmethod
    def explicit_nonempty(
        cls, selections: Sequence[ChatSelectionSnapshot]
    ) -> EditSelectionCollectionState:
        return cls(
            kind=EditSelectionCollectionKind.EXPLICIT_NONEMPTY,
            selections=tuple(selections),
        )


def message_metadata_from_selections(
    selections: Sequence[ChatSelectionSnapshot],
) -> ChatMessageMetadata | None:
    """Persist ordered human selections without observability details."""

    return (
        {"selections": chat_selection_snapshots_to_metadata(selections)}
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


def edited_message_metadata(
    *,
    selection_collection_state: EditSelectionCollectionState,
    human_message: ChatMessage,
) -> ChatMessageMetadata | None:
    """Apply collection intent while preserving unrelated message metadata."""

    if selection_collection_state.kind is EditSelectionCollectionKind.OMITTED:
        return coerce_chat_message_metadata(human_message)
    stored_metadata = _stored_message_metadata(human_message)
    metadata = (
        {key: value for key, value in stored_metadata.items() if key != "selections"}
        if stored_metadata is not None
        else {}
    )
    if selection_collection_state.kind is EditSelectionCollectionKind.EXPLICIT_NONEMPTY:
        metadata["selections"] = chat_selection_snapshots_to_metadata(
            selection_collection_state.selections
        )
    elif (
        selection_collection_state.kind
        is not EditSelectionCollectionKind.EXPLICIT_EMPTY
    ):
        raise AssertionError(
            f"unreachable edit selection collection state: {selection_collection_state.kind!r}"
        )
    return cast(ChatMessageMetadata, metadata) if metadata else None


def edit_selections_or_message_selections(
    *,
    selection_collection_state: EditSelectionCollectionState,
    human_message: ChatMessage,
) -> tuple[ChatSelectionSnapshot, ...]:
    """Choose the collection used to rebuild edited turn context."""

    if selection_collection_state.kind is EditSelectionCollectionKind.OMITTED:
        return tuple(stored_message_selections(human_message))
    if selection_collection_state.kind is EditSelectionCollectionKind.EXPLICIT_EMPTY:
        return ()
    if selection_collection_state.kind is EditSelectionCollectionKind.EXPLICIT_NONEMPTY:
        return selection_collection_state.selections
    raise AssertionError(
        f"unreachable edit selection collection state: {selection_collection_state.kind!r}"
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
        key: value for key, value in metadata_json.items() if key != "selections"
    }
    if "selections" in metadata_json:
        clean["selections"] = chat_selection_snapshots_to_metadata(
            _required_stored_selections(
                metadata_json.get("selections"),
                message_id=message.id,
            )
        )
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


def message_turn_id(message: ChatMessage) -> UUID | None:
    return message.turn_id
