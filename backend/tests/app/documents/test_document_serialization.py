from __future__ import annotations

from uuid import uuid4

import pytest

from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import Document
from app.documents.serialization.documents import serialize_document


@pytest.mark.parametrize(
    ("status", "rag_state"),
    [
        (DocumentStatus.chunks_pending, RAGIndexingState.queued),
        (DocumentStatus.indexing_pending, RAGIndexingState.active),
        (DocumentStatus.indexing_failed, RAGIndexingState.interrupted),
        (DocumentStatus.indexing_failed, None),
        (DocumentStatus.indexed, RAGIndexingState.completed),
    ],
)
async def test_document_serialization_reports_persisted_rag_state(
    session_factory,
    status: DocumentStatus,
    rag_state: RAGIndexingState | None,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Canonical state",
                original_filename="canonical.pdf",
                file_size=1,
                checksum_sha256="a" * 64,
                status=status,
                rag_indexing_state=rag_state,
                rag_indexing_run_token=(
                    uuid4()
                    if rag_state in {RAGIndexingState.queued, RAGIndexingState.active}
                    else None
                ),
            )
        )
        await session.commit()
        document = await session.get(Document, document_id)
        assert document is not None

        serialized = serialize_document(document, project_ids=[])

    assert serialized.status is status
    assert serialized.rag_indexing_state is rag_state
