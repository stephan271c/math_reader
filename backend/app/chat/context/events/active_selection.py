"""Generated-context event for the user's current PDF text selection.

The payload is the app-owned ``SelectionInput`` subset that can be rendered
back into model context on reruns, edits, and persisted chat replay.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING
from uuid import UUID

from app.chat.context.generated_metadata import (
    ActiveSelectionContextMetadata,
    active_selection_context_metadata,
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.parse_errors import GeneratedContextMetadataParseError
from app.chat.context.rendering import render_active_selection_context
from app.chat.context.selection_types import (
    SelectionInput,
    selection_input_from_metadata,
)

if TYPE_CHECKING:
    from app.chat.context.generated_records import GeneratedContextRecord


def active_selection_draft(
    selection: SelectionInput | None,
) -> GeneratedContextMessageDraft | None:
    """Build the rendered selection context row when the turn has a selection."""

    if selection is None:
        return None
    return GeneratedContextMessageDraft(
        event="active_selection",
        content=render_active_selection_context(selection),
        metadata_json=active_selection_context_metadata(selection),
    )


def parse_active_selection_context_metadata(
    payload: object,
) -> ActiveSelectionContextMetadata:
    """Validate the stored ``active_selection`` metadata object before replay."""

    if not isinstance(payload, Mapping):
        raise GeneratedContextMetadataParseError(
            "active_selection generated context metadata must be an object"
        )
    if "selection" not in payload:
        raise GeneratedContextMetadataParseError(
            "active_selection generated context metadata is missing selection"
        )
    if frozenset(payload) != frozenset(("selection",)):
        raise GeneratedContextMetadataParseError(
            "active_selection generated context metadata has invalid keys"
        )

    selection = selection_input_from_metadata(payload["selection"])
    if selection is None:
        raise GeneratedContextMetadataParseError(
            "active_selection generated context metadata has malformed selection"
        )
    return {"selection": selection}


def parse_active_selection_generated_context_record(
    human_message_id: UUID,
    payload: object,
) -> "GeneratedContextRecord":
    """Rehydrate one persisted active-selection generated-context row."""

    from app.chat.context.generated_records import ActiveSelectionGeneratedContext

    metadata = parse_active_selection_context_metadata(payload)
    return ActiveSelectionGeneratedContext(
        event="active_selection",
        human_message_id=human_message_id,
        metadata_json=metadata,
        selection=metadata["selection"],
    )


def active_selection_from_generated_context_record(
    record: "GeneratedContextRecord",
) -> SelectionInput:
    """Return the selection only from an active-selection context record."""

    from app.chat.context.generated_records import (
        ActiveSelectionGeneratedContext,
        GeneratedContextInvariantError,
    )

    if not isinstance(record, ActiveSelectionGeneratedContext):
        raise GeneratedContextInvariantError(
            f"Expected active_selection generated context, got {record.event!r}."
        )
    return record.selection
