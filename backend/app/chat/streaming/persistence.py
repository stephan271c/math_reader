"""Persistence boundary for completed assistant stream responses."""

from __future__ import annotations

from uuid import UUID

from app.chat.context.message_metadata_types import (
    ChatMessageMetadata,
    CitationContextMetadata,
    PersistedUiPart,
    StreamMessageMetadata,
)
from app.chat.context.types import PdfChatContext
from app.chat.enums import ChatMessageRole
from app.chat.runs.replacement import ChatReplacementPlan, apply_replacement_plan
from app.chat.repository import ChatRepository
from app.db.session import get_session_factory

__all__ = [
    "citation_context_from_chat_context",
    "persist_assistant_message",
    "stream_message_metadata",
]


async def persist_assistant_message(
    *,
    thread_id: UUID,
    assistant_message_id: UUID,
    turn_id: UUID,
    emitted_text: str,
    persisted_ui_parts: list[PersistedUiPart],
    citation_context: CitationContextMetadata | None = None,
    replacement_plan: ChatReplacementPlan | None = None,
) -> None:
    """Persist the assembled assistant text and replayable UI parts atomically."""

    session_factory = get_session_factory()
    async with session_factory() as session:
        repository = ChatRepository(session)
        await apply_replacement_plan(
            repository=repository,
            thread_id=thread_id,
            replacement_plan=replacement_plan,
        )
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content=emitted_text,
            message_id=assistant_message_id,
            metadata_json=_assistant_metadata(
                emitted_text=emitted_text,
                persisted_ui_parts=persisted_ui_parts,
                citation_context=citation_context,
            ),
            turn_id=turn_id,
        )
        await session.commit()


def _assistant_metadata(
    *,
    emitted_text: str,
    persisted_ui_parts: list[PersistedUiPart],
    citation_context: CitationContextMetadata | None = None,
) -> ChatMessageMetadata | None:
    """Build stored metadata for stream-only details that survive rehydration."""

    metadata: ChatMessageMetadata = {}
    if persisted_ui_parts:
        metadata["ui_parts"] = persisted_ui_parts
    if citation_context is not None:
        metadata["citation_context"] = citation_context
    if not emitted_text:
        metadata["empty_response"] = True
    return metadata or None


def citation_context_from_chat_context(
    context: PdfChatContext,
) -> CitationContextMetadata | None:
    """Capture the active PDF context as stable message metadata."""

    document_id = context["currentPdfDocumentId"]
    if not isinstance(document_id, str) or not document_id.strip():
        return None
    return {"current_pdf_document_id": document_id.strip()}


def stream_message_metadata(
    *,
    assistant_message_id: UUID,
    citation_context: CitationContextMetadata | None,
) -> StreamMessageMetadata:
    """Build metadata sent during streaming for client-side message correlation."""

    metadata: StreamMessageMetadata = {"backend_message_id": str(assistant_message_id)}
    if citation_context is not None:
        metadata["citation_context"] = citation_context
    return metadata
