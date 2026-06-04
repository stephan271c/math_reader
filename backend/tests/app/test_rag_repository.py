from __future__ import annotations

from uuid import uuid4

from sqlalchemy import select

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import RagChunkDraft
from app.rag.models import DocumentChunk
from app.rag.repository import RAGRepository


async def test_replace_document_chunks_computes_missing_search_text(
    session_factory,
) -> None:
    document_id = uuid4()

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                content_type="application/pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexed,
            )
        )
        await RAGRepository(session).replace_document_chunks(
            document_id=document_id,
            chunks=[
                RagChunkDraft(
                    chunk_id="chunk_001",
                    text="The rendered inequality α ≤ beta appears here.",
                    pdf_regions=[{"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}],
                    line_regions=[
                        {"page_index": 0, "bbox_2d": None, "global_line_index": 7}
                    ],
                )
            ],
            embeddings=[[0.1, 0.0]],
        )
        await session.commit()

    async with session_factory() as session:
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )

    assert chunk is not None
    assert chunk.search_text == "the rendered inequality alpha le beta appears here"
    assert chunk.pdf_regions_json == [
        {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
    ]
    assert chunk.line_regions_json == [
        {"page_index": 0, "bbox_2d": None, "global_line_index": 7}
    ]


async def test_store_rag_result_does_not_update_document_lifecycle_status(
    session_factory,
) -> None:
    document_id = uuid4()

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                content_type="application/pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexing_pending,
                processing_progress_json={"phase": "indexing"},
            )
        )
        await RAGRepository(session).store_rag_result(
            document_id=document_id,
            rag_manifest_json={"chunk_count": 1},
            chunks=[
                RagChunkDraft(
                    chunk_id="chunk_001",
                    text="A persisted chunk.",
                )
            ],
            embeddings=[[0.1, 0.0]],
        )
        await session.commit()

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )

    assert document is not None
    assert artifact is not None
    assert chunk is not None
    assert document.status == DocumentStatus.indexing_pending
    assert document.processing_progress_json == {"phase": "indexing"}
    assert artifact.rag_manifest_json == {"chunk_count": 1}
    assert chunk.text == "A persisted chunk."


async def test_replace_document_chunks_persists_valid_region_payloads_exactly(
    session_factory,
) -> None:
    document_id = uuid4()

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                content_type="application/pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexed,
            )
        )
        await RAGRepository(session).replace_document_chunks(
            document_id=document_id,
            chunks=[
                RagChunkDraft(
                    chunk_id="chunk_001",
                    text="A persisted chunk.",
                    pdf_regions=[{"page_index": 2, "bbox_2d": [5, 6, 7, 8]}],
                    line_regions=[
                        {"page_index": 2, "bbox_2d": [1, 2, 3, 4]},
                        {"page_index": 2, "block_index": 4, "line_index": 5},
                    ],
                )
            ],
            embeddings=[[0.1, 0.0]],
        )
        await session.commit()

    async with session_factory() as session:
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )

    assert chunk is not None
    assert chunk.pdf_regions_json == [
        {"page_index": 2, "bbox_2d": [5.0, 6.0, 7.0, 8.0]}
    ]
    assert chunk.line_regions_json == [
        {"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]},
        {"page_index": 2, "bbox_2d": None, "block_index": 4, "line_index": 5},
    ]
