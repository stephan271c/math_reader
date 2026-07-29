"""Human-message metadata helpers for selections and replay semantics."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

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
from app.chat.schemas import ActiveSelectionRequest
from app.selection.debug_metrics import sanitize_selection_debug_metrics

logger = logging.getLogger("app.chat.runs.service")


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
