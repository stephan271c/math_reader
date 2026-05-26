from __future__ import annotations

from collections.abc import Iterable
from uuid import UUID

from app.documents.schemas import DocumentChatAnchorRead, DocumentRead


def serialize_document(
    document,
    project_ids: list[UUID] | None = None,
) -> DocumentRead:
    if project_ids is None:
        project_ids = [link.project_id for link in document.project_links]
    return DocumentRead.model_validate(document).model_copy(
        update={"project_ids": project_ids}
    )


def serialize_documents(documents: Iterable) -> list[DocumentRead]:
    return [serialize_document(document) for document in documents]


def serialize_chat_anchor(anchor) -> DocumentChatAnchorRead:
    return DocumentChatAnchorRead(
        id=anchor.id,
        document_id=anchor.document_id,
        thread_id=anchor.thread_id,
        message_id=anchor.message_id,
        selected_text=anchor.selected_text,
        pages=anchor.pages_json,
        source_offsets=anchor.source_offsets_json,
        sentence_indices=anchor.sentence_indices_json,
        created_at=anchor.created_at,
        updated_at=anchor.updated_at,
    )
