"""Generated context for the user's ordered PDF text selections."""

from __future__ import annotations

from collections.abc import Sequence

from app.chat.context.generated_snapshots import ActiveSelectionsContextSnapshot
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.selection_types import ChatSelectionSnapshot


def active_selections_draft(
    selections: Sequence[ChatSelectionSnapshot],
) -> GeneratedContextMessageDraft | None:
    """Build one context row containing the complete ordered collection."""

    if not selections:
        return None
    snapshot = ActiveSelectionsContextSnapshot(selections=tuple(selections))
    return GeneratedContextMessageDraft(
        snapshot=snapshot,
        content=snapshot.render(),
    )
