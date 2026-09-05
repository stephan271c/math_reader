"""Derived lexical search projection for canonical chat message parts."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from app.chat.message_parts import (
    MessagePartsDocumentV1,
    StoredTextPart,
    message_parts_from_storage,
)
from doc_processing.retrieval.search_normalization import (
    SEARCH_NORMALIZATION_PROFILE,
    normalize_search_text,
)

CHAT_SEARCH_NORMALIZATION_PROFILE = SEARCH_NORMALIZATION_PROFILE
CHAT_MESSAGE_SEARCH_TEXT_FTS_GIN_INDEX_NAME = (
    "ix_chat_messages_search_text_simple_fts_gin"
)


@dataclass(frozen=True, slots=True)
class ChatSearchProjection:
    """Original excerpt segments plus their rebuildable normalized document."""

    text_parts: tuple[str, ...]
    search_text: str


def project_chat_message_search(
    document: MessagePartsDocumentV1,
) -> ChatSearchProjection:
    """Project only canonical visible text parts, preserving their order."""

    text_parts = tuple(
        part.text for part in document.parts if isinstance(part, StoredTextPart)
    )
    return ChatSearchProjection(
        text_parts=text_parts,
        search_text=normalize_search_text("\n\n".join(text_parts)),
    )


def project_stored_chat_message_search(
    raw: object,
    *,
    message_id: UUID,
) -> ChatSearchProjection:
    """Decode a canonical row strictly before deriving its search projection."""

    return project_chat_message_search(
        message_parts_from_storage(raw, message_id=message_id)
    )


__all__ = [
    "CHAT_MESSAGE_SEARCH_TEXT_FTS_GIN_INDEX_NAME",
    "CHAT_SEARCH_NORMALIZATION_PROFILE",
    "ChatSearchProjection",
    "project_chat_message_search",
    "project_stored_chat_message_search",
]
