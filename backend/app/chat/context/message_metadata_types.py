"""Human chat-message metadata and ephemeral stream metadata."""

from __future__ import annotations

from typing import NotRequired, TypedDict, cast

from pydantic import BaseModel, ConfigDict

from app.chat.context.selection_types import (
    ChatSelection,
    CompactChatSelectionMetadata,
    compact_chat_selections_to_storage,
)


class CitationContextMetadata(TypedDict):
    current_pdf_document_id: str | None


class StreamMessageMetadata(TypedDict, total=False):
    """Ephemeral presentation context that is not owned by stream identity."""

    citation_context: NotRequired[CitationContextMetadata]


class HumanChatMessageMetadata(BaseModel):
    """Canonical metadata written only for a human chat message."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    selections: tuple[ChatSelection, ...]


def human_metadata_to_storage(
    metadata: HumanChatMessageMetadata,
) -> dict[str, object]:
    return {
        "selections": cast(
            list[CompactChatSelectionMetadata],
            compact_chat_selections_to_storage(metadata.selections),
        ),
    }
