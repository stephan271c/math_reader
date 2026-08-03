"""Human-message metadata helpers for selections and replay semantics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from app.chat.context.message_metadata_types import (
    HumanChatMessageMetadataV2,
)
from app.chat.context.selection_types import (
    ChatSelection,
)
from app.chat.runs.commands import (
    EditSelectionIntent,
    OmittedEditSelections,
)


@dataclass(frozen=True, slots=True)
class ResolvedEditSelections:
    """The one immutable selection value retained by an admitted Edit."""

    selections: tuple[ChatSelection, ...]
    selection_was_explicit: bool


def message_metadata_from_selections(
    selections: Sequence[ChatSelection],
) -> HumanChatMessageMetadataV2 | None:
    """Persist ordered human selections without observability details."""

    return (
        HumanChatMessageMetadataV2.model_construct(
            message_schema_version=2,
            selections=tuple(selections),
        )
        if selections
        else None
    )


def resolve_edit_selections(
    *,
    selection_intent: EditSelectionIntent[ChatSelection],
    stored_selections: Sequence[ChatSelection],
) -> ResolvedEditSelections:
    """Preserve omitted snapshot selections or admit an explicit replacement."""

    if isinstance(selection_intent, OmittedEditSelections):
        selections = tuple(stored_selections)
    else:
        selections = selection_intent.selections
    return ResolvedEditSelections(
        selections=selections,
        selection_was_explicit=not isinstance(
            selection_intent,
            OmittedEditSelections,
        ),
    )
