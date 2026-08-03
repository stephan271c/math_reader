"""Human-message metadata helpers for selections and replay semantics."""

from __future__ import annotations

from collections.abc import Sequence
from app.chat.context.message_metadata_types import (
    HumanChatMessageMetadataV2,
)
from app.chat.context.selection_types import (
    ChatSelection,
)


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
