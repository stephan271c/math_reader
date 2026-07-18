"""Generated context for the user's ordered PDF text selections."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING
from uuid import UUID

from app.chat.context.generated_metadata import (
    ActiveSelectionsContextMetadata,
    active_selections_context_metadata,
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.parse_errors import GeneratedContextMetadataParseError
from app.chat.context.rendering import render_active_selections_context
from app.chat.context.selection_types import (
    ChatSelectionSnapshot,
    ChatSelectionSnapshotDecodeError,
    hydrate_chat_selection_snapshots,
)

if TYPE_CHECKING:
    from app.chat.context.generated_records import GeneratedContextRecord


def active_selections_draft(
    selections: Sequence[ChatSelectionSnapshot],
) -> GeneratedContextMessageDraft | None:
    """Build one context row containing the complete ordered collection."""

    if not selections:
        return None
    return GeneratedContextMessageDraft(
        event="active_selections",
        content=render_active_selections_context(selections),
        metadata_json=active_selections_context_metadata(selections),
    )


def parse_active_selections_context_metadata(
    payload: object,
) -> tuple[ChatSelectionSnapshot, ...]:
    """Validate canonical non-empty ``active_selections`` metadata."""

    if not isinstance(payload, Mapping):
        raise GeneratedContextMetadataParseError(
            "active_selections generated context metadata must be an object"
        )
    if "selections" not in payload:
        raise GeneratedContextMetadataParseError(
            "active_selections generated context metadata is missing selections"
        )
    if frozenset(payload) != frozenset(("selections",)):
        raise GeneratedContextMetadataParseError(
            "active_selections generated context metadata has invalid keys"
        )

    try:
        selections = hydrate_chat_selection_snapshots(
            payload["selections"],
            require_non_empty=True,
        )
    except ChatSelectionSnapshotDecodeError as exc:
        raise GeneratedContextMetadataParseError(
            "active_selections generated context metadata has malformed selections"
        ) from exc
    return tuple(selections)


def parse_active_selections_generated_context_record(
    human_message_id: UUID,
    payload: object,
) -> "GeneratedContextRecord":
    """Rehydrate one persisted active-selections generated-context row."""

    from app.chat.context.generated_records import ActiveSelectionsGeneratedContext

    selections = parse_active_selections_context_metadata(payload)
    metadata: ActiveSelectionsContextMetadata = active_selections_context_metadata(
        selections
    )
    return ActiveSelectionsGeneratedContext(
        event="active_selections",
        human_message_id=human_message_id,
        metadata_json=metadata,
        selections=selections,
    )


def active_selections_from_generated_context_record(
    record: "GeneratedContextRecord",
) -> tuple[ChatSelectionSnapshot, ...]:
    """Return selections only from an active-selections context record."""

    from app.chat.context.generated_records import (
        ActiveSelectionsGeneratedContext,
        GeneratedContextInvariantError,
    )

    if not isinstance(record, ActiveSelectionsGeneratedContext):
        raise GeneratedContextInvariantError(
            f"Expected active_selections generated context, got {record.event!r}."
        )
    return record.selections
