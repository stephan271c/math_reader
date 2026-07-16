"""Generated context for the user's ordered PDF text selections."""

from __future__ import annotations

from collections.abc import Mapping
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
    SelectionInputs,
    selection_inputs_from_metadata,
)

if TYPE_CHECKING:
    from app.chat.context.generated_records import GeneratedContextRecord


def active_selections_draft(
    selections: SelectionInputs,
) -> GeneratedContextMessageDraft | None:
    """Build one context row containing the complete ordered collection."""

    if not selections:
        return None
    validated = selection_inputs_from_metadata(selections, require_non_empty=True)
    if validated is None:
        raise ValueError("active selections are malformed or exceed collection limits")
    return GeneratedContextMessageDraft(
        event="active_selections",
        content=render_active_selections_context(validated),
        metadata_json=active_selections_context_metadata(validated),
    )


def parse_active_selections_context_metadata(
    payload: object,
) -> ActiveSelectionsContextMetadata:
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

    selections = selection_inputs_from_metadata(
        payload["selections"],
        require_non_empty=True,
    )
    if selections is None:
        raise GeneratedContextMetadataParseError(
            "active_selections generated context metadata has malformed selections"
        )
    return {"selections": selections}


def parse_active_selections_generated_context_record(
    human_message_id: UUID,
    payload: object,
) -> "GeneratedContextRecord":
    """Rehydrate one persisted active-selections generated-context row."""

    from app.chat.context.generated_records import ActiveSelectionsGeneratedContext

    metadata = parse_active_selections_context_metadata(payload)
    return ActiveSelectionsGeneratedContext(
        event="active_selections",
        human_message_id=human_message_id,
        metadata_json=metadata,
        selections=metadata["selections"],
    )


def active_selections_from_generated_context_record(
    record: "GeneratedContextRecord",
) -> SelectionInputs:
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
