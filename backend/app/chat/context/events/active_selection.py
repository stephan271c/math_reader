from __future__ import annotations

from typing import TYPE_CHECKING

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
    if selection is None:
        return None
    return GeneratedContextMessageDraft(
        event="active_selection",
        content=render_active_selection_context(selection),
        metadata_json=active_selection_context_metadata(selection),
    )


def coerce_active_selection_context_metadata(
    payload: object,
) -> ActiveSelectionContextMetadata | None:
    if not isinstance(payload, dict):
        return None
    selection = selection_input_from_metadata(payload.get("selection"))
    return {"selection": selection} if selection is not None else None


def parse_active_selection_context_metadata(
    payload: object,
) -> ActiveSelectionContextMetadata:
    metadata = coerce_active_selection_context_metadata(payload)
    if metadata is None:
        raise GeneratedContextMetadataParseError(
            "active_selection generated context metadata is malformed"
        )
    return metadata


def active_selection_from_generated_context_record(
    record: "GeneratedContextRecord",
) -> SelectionInput:
    from app.chat.context.generated_records import (
        ActiveSelectionGeneratedContext,
        GeneratedContextInvariantError,
    )

    if not isinstance(record, ActiveSelectionGeneratedContext):
        raise GeneratedContextInvariantError(
            f"Expected active_selection generated context, got {record.event!r}."
        )
    return record.selection
