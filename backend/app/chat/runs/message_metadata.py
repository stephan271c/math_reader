"""Human-message metadata helpers for selections and replay semantics."""

from __future__ import annotations

from collections.abc import Sequence
from app.chat.context.message_metadata_types import (
    HumanChatMessageMetadata,
)
from app.chat.context.selection_types import (
    ChatSelection,
)
from app.chat.context.chat_annotation_types import ChatAnnotation


def message_metadata_from_selections(
    selections: Sequence[ChatSelection],
    chat_annotations: Sequence[ChatAnnotation] = (),
) -> HumanChatMessageMetadata | None:
    """Persist ordered human selections without observability details."""

    return (
        HumanChatMessageMetadata.model_construct(
            selections=tuple(selections), chat_annotations=tuple(chat_annotations)
        )
        if selections or chat_annotations
        else None
    )
