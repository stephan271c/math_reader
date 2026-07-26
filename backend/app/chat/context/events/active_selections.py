"""Generated context for the user's ordered PDF text selections."""

from __future__ import annotations

from collections.abc import Sequence

from app.chat.context.rendering import render_active_selections_context
from app.chat.context.generated_types import MetadataFreeGeneratedContextMessageDraft
from app.chat.context.selection_types import ChatSelectionSnapshot


def active_selections_draft(
    selections: Sequence[ChatSelectionSnapshot],
) -> MetadataFreeGeneratedContextMessageDraft | None:
    """Build one context row containing the complete ordered collection."""

    if not selections:
        return None
    return MetadataFreeGeneratedContextMessageDraft(
        event="active_selections",
        content=render_active_selections_context(selections),
    )
