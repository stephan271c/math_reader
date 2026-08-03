"""Human chat-message metadata and ephemeral stream metadata."""

from __future__ import annotations

from typing import Final, Literal, NotRequired, TypedDict, cast

from pydantic import BaseModel, ConfigDict

from app.chat.context.selection_types import (
    ChatSelection,
    ChatSelectionMetadataV1,
    chat_selections_to_storage_v1,
)

CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION: Final = 2
CURRENT_ASSISTANT_MESSAGE_METADATA_SCHEMA_VERSION: Final = 3
CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY: Final = "message_schema_version"


class CitationContextMetadata(TypedDict):
    current_pdf_document_id: str | None


class StreamMessageMetadata(TypedDict, total=False):
    """Ephemeral presentation context that is not owned by stream identity."""

    citation_context: NotRequired[CitationContextMetadata]


class HumanChatMessageMetadataV2(BaseModel):
    """Canonical metadata written only for a human chat message."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message_schema_version: Literal[2]
    selections: tuple[ChatSelection, ...]


def human_metadata_to_storage(
    metadata: HumanChatMessageMetadataV2,
) -> dict[str, object]:
    return {
        "message_schema_version": metadata.message_schema_version,
        "selections": cast(
            list[ChatSelectionMetadataV1],
            chat_selections_to_storage_v1(metadata.selections),
        ),
    }
