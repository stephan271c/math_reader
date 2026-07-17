"""Human-message metadata helpers for selections and replay semantics."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
from typing import Any, cast
from uuid import UUID

from app.chat.context.message_metadata_types import ChatMessageMetadata
from app.chat.context.selection_types import (
    SelectionInputs,
    selection_inputs_from_metadata,
    selections_without_debug_metrics,
)
from app.chat.models import ChatMessage
from app.selection.debug_metrics import sanitize_selection_debug_metrics

logger = logging.getLogger("app.chat.runs.service")


class ChatSelectionsMetadataInvalidError(RuntimeError):
    """Raised when persisted human-message selections metadata is malformed."""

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
    selections: SelectionInputs = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, EditSelectionCollectionKind):
            raise ValueError(f"unknown edit selection collection state: {self.kind!r}")
        selections = list(self.selections)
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
        cls, selections: SelectionInputs
    ) -> EditSelectionCollectionState:
        return cls(
            kind=EditSelectionCollectionKind.EXPLICIT_NONEMPTY,
            selections=selections,
        )


def message_metadata_from_selections(
    selections: SelectionInputs,
) -> ChatMessageMetadata | None:
    """Persist ordered human selections without observability details."""

    selections = selections_without_debug_metrics(selections)
    return {"selections": selections} if selections else None


def log_selection_debug_metrics(
    *,
    selections: SelectionInputs,
    thread_id: UUID,
    human_message_id: UUID,
) -> None:
    """Emit sanitized metrics independently for each ordered member."""

    selection_count = len(selections)
    for selection_index, selection in enumerate(selections):
        metrics = sanitize_selection_debug_metrics(selection.get("debug_metrics"))
        if metrics is None:
            continue
        payload = {
            "thread_id": str(thread_id),
            "human_message_id": str(human_message_id),
            "selection_count": selection_count,
            "selection_index": selection_index,
            "document_id": selection.get("document_id"),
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
        return coerce_chat_message_metadata(human_message.metadata_json)
    metadata = (
        {
            key: value
            for key, value in human_message.metadata_json.items()
            if key != "selections"
        }
        if isinstance(human_message.metadata_json, dict)
        else {}
    )
    if selection_collection_state.kind is EditSelectionCollectionKind.EXPLICIT_NONEMPTY:
        metadata["selections"] = selections_without_debug_metrics(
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
) -> SelectionInputs:
    """Choose the collection used to rebuild edited turn context."""

    if selection_collection_state.kind is EditSelectionCollectionKind.OMITTED:
        return selections_without_debug_metrics(
            stored_message_selections(human_message)
        )
    if selection_collection_state.kind is EditSelectionCollectionKind.EXPLICIT_EMPTY:
        return []
    if selection_collection_state.kind is EditSelectionCollectionKind.EXPLICIT_NONEMPTY:
        return selections_without_debug_metrics(selection_collection_state.selections)
    raise AssertionError(
        f"unreachable edit selection collection state: {selection_collection_state.kind!r}"
    )


def stored_message_selections(message: ChatMessage) -> SelectionInputs:
    """Return stored selections, failing loudly if a present list is malformed."""

    if not isinstance(message.metadata_json, dict):
        return []
    if "selections" not in message.metadata_json:
        return []
    return _required_stored_selections(message.metadata_json.get("selections"))


def coerce_chat_message_metadata(
    metadata_json: dict[str, Any] | None,
) -> ChatMessageMetadata | None:
    """Preserve message metadata while revalidating the selection subpayload."""

    if not isinstance(metadata_json, dict):
        return None

    clean: dict[str, Any] = {
        key: value for key, value in metadata_json.items() if key != "selections"
    }
    if "selections" in metadata_json:
        clean["selections"] = _required_stored_selections(
            metadata_json.get("selections")
        )
    if not clean:
        return None
    return cast(ChatMessageMetadata, clean)


def _required_stored_selections(value: object) -> SelectionInputs:
    selections = selection_inputs_from_metadata(value, require_non_empty=True)
    if selections is None:
        raise ChatSelectionsMetadataInvalidError(
            "Stored chat message selections metadata is malformed."
        )
    return selections_without_debug_metrics(selections)


def message_turn_id(message: ChatMessage) -> UUID | None:
    turn_id = getattr(message, "turn_id", None)
    return UUID(str(turn_id)) if turn_id is not None else None
