"""Human-message metadata helpers for selections and replay semantics."""

from __future__ import annotations

from collections.abc import Sequence
from app.chat.context.message_metadata_types import (
    HumanChatMessageMetadata,
)
from app.chat.context.selection_types import (
    ChatSelection,
)


def message_metadata_from_selections(
    selections: Sequence[ChatSelection],
) -> HumanChatMessageMetadata | None:
    """Persist ordered human selections without observability details."""

    return (
        HumanChatMessageMetadata.model_construct(selections=tuple(selections))
        if selections
        else None
    )
