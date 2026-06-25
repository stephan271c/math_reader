from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import (
    RagChunkDraft,
    RagEmbeddedChunk,
    RagEmbeddedIndexingDraft,
    RagIndexingDraft,
)
from app.rag.chunk_contracts import RAGChunkContractError
from app.rag.models import DocumentChunk
from app.rag.repository import RAGRepository


def _embedded_chunk(
    chunk: RagChunkDraft,
    embedding: list[float] | None = None,
    *,
    fill_search_text: bool = True,
) -> RagEmbeddedChunk:
    if fill_search_text and chunk.search_text is None:
        chunk = chunk.model_copy(
            update={"search_text": f"search text for {chunk.chunk_id}"}
        )
    return RagEmbeddedChunk.from_chunk(
        chunk=chunk,
        embedding=embedding or [0.1, 0.0],
    )


def _embedded_result(
    result: RagIndexingDraft,
    embeddings: list[list[float]],
) -> RagEmbeddedIndexingDraft:
    chunks = tuple(
        chunk.model_copy(update={"search_text": f"search text for {chunk.chunk_id}"})
        if chunk.search_text is None
        else chunk
        for chunk in result.chunks
    )
    result = result.model_copy(update={"chunks": chunks})
    return result.with_embeddings(embeddings)


@pytest.mark.parametrize("search_text", [None, " \n\t"])
async def test_replace_document_chunks_rejects_missing_or_blank_search_text(
    session_factory,
    search_text: str | None,
) -> None:
    document_id = uuid4()

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexed,
            )
        )
        chunk = RagChunkDraft(
            chunk_id="chunk_001",
            text="The rendered inequality α ≤ beta appears here.",
            search_text=search_text,
            pdf_regions=[{"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}],
            line_regions=[{"page_index": 0, "bbox_2d": None, "global_line_index": 7}],
        )
        with pytest.raises(RAGChunkContractError, match="search_text"):
            await RAGRepository(session).replace_document_chunks(
                document_id=document_id,
                embedded_chunks=[_embedded_chunk(chunk, fill_search_text=False)],
            )

        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert chunks == []


async def test_replace_document_chunks_persists_provided_search_text_exactly(
    session_factory,
) -> None:
    document_id = uuid4()

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexed,
            )
        )
        chunk = RagChunkDraft(
            chunk_id="chunk_001",
            text="The rendered inequality α ≤ beta appears here.",
            search_text="chunker supplied retrieval text",
            pdf_regions=[{"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}],
            line_regions=[{"page_index": 0, "bbox_2d": None, "global_line_index": 7}],
        )
        await RAGRepository(session).replace_document_chunks(
            document_id=document_id,
            embedded_chunks=[_embedded_chunk(chunk)],
        )
        await session.commit()

    async with session_factory() as session:
        persisted_chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )

    assert persisted_chunk is not None
    assert persisted_chunk.search_text == "chunker supplied retrieval text"
    assert persisted_chunk.pdf_regions_json == [
        {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
    ]
    assert persisted_chunk.line_regions_json == [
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
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexing_pending,
                processing_progress_json={"phase": "indexing"},
            )
        )
        session.add(
            DocumentArtifact(
                document_id=document_id,
                source_pdf=b"%PDF-1.4 source",
                ocr_markdown="OCR markdown",
                ocr_blocks_json=[],
            )
        )
        result = RagIndexingDraft(
            chunk_count=1,
            oversized_chunk_count=0,
            rag_manifest={"chunk_count": 1, "oversized_chunk_count": 0},
            chunks=[
                RagChunkDraft(
                    chunk_id="chunk_001",
                    text="A persisted chunk.",
                    pdf_regions=[],
                    line_regions=[],
                )
            ],
        )
        await RAGRepository(session).store_rag_result(
            document_id=document_id,
            result=_embedded_result(result, [[0.1, 0.0]]),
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
    assert artifact.rag_manifest_json == {
        "chunk_count": 1,
        "oversized_chunk_count": 0,
    }
    assert chunk.text == "A persisted chunk."
    assert chunk.search_text == "search text for chunk_001"


async def test_store_rag_result_rejects_missing_search_text_before_writes(
    session_factory,
) -> None:
    document_id = uuid4()
    result = RagIndexingDraft(
        chunk_count=1,
        oversized_chunk_count=0,
        rag_manifest={"chunk_count": 1, "oversized_chunk_count": 0},
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="A persisted chunk.",
                pdf_regions=[],
                line_regions=[],
            )
        ],
    )

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexed,
            )
        )
        session.add(
            DocumentArtifact(
                document_id=document_id,
                source_pdf=b"%PDF-1.4 source",
                ocr_markdown="OCR markdown",
                ocr_blocks_json=[],
                rag_manifest_json={"chunk_count": 99},
            )
        )
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="stale_chunk",
                text="Stale chunk.",
                search_text="stale chunk",
            )
        )
        await session.flush()

        with pytest.raises(RAGChunkContractError, match="search_text"):
            await RAGRepository(session).store_rag_result(
                document_id=document_id,
                result=result.with_embeddings([[0.1, 0.0]]),
            )

        artifact = await session.get(DocumentArtifact, document_id)
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert artifact is not None
    assert artifact.rag_manifest_json == {"chunk_count": 99}
    assert [chunk.chunk_id for chunk in chunks] == ["stale_chunk"]


async def test_replace_document_chunks_rejects_invalid_chunk_spans_before_writes(
    session_factory,
) -> None:
    document_id = uuid4()
    valid_chunk = _embedded_chunk(
        RagChunkDraft(
            chunk_id="chunk_001",
            text="A persisted chunk.",
            search_text="a persisted chunk",
            pdf_regions=[],
            line_regions=[],
        )
    )
    invalid_chunk = valid_chunk.model_copy(
        update={"page_start_index": 2, "page_end_index": 1}
    )

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexed,
            )
        )
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="stale_chunk",
                text="Stale chunk.",
                search_text="stale chunk",
            )
        )
        await session.flush()

        with pytest.raises(RAGChunkContractError, match="page_start_index"):
            await RAGRepository(session).replace_document_chunks(
                document_id=document_id,
                embedded_chunks=[invalid_chunk],
            )

        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert [chunk.chunk_id for chunk in chunks] == ["stale_chunk"]


async def test_store_rag_result_persists_manifest_and_chunks_from_same_draft(
    session_factory,
) -> None:
    document_id = uuid4()
    result = RagIndexingDraft(
        chunk_count=2,
        oversized_chunk_count=1,
        rag_manifest={
            "chunk_count": 2,
            "oversized_chunk_count": 1,
            "chunker_version": "test",
        },
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="A persisted chunk.",
                pdf_regions=[],
                line_regions=[],
            ),
            RagChunkDraft(
                chunk_id="chunk_002",
                text="A persisted oversized chunk.",
                pdf_regions=[],
                line_regions=[],
                oversized=True,
            ),
        ],
    )

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexed,
            )
        )
        session.add(
            DocumentArtifact(
                document_id=document_id,
                source_pdf=b"%PDF-1.4 source",
                ocr_markdown="OCR markdown",
                ocr_blocks_json=[],
            )
        )
        await RAGRepository(session).store_rag_result(
            document_id=document_id,
            result=_embedded_result(result, [[0.1, 0.0], [0.0, 0.1]]),
        )
        await session.commit()

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        chunks = (
            await session.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_id)
            )
        ).all()

    assert artifact is not None
    assert artifact.rag_manifest_json["chunk_count"] == len(result.chunks)
    assert artifact.rag_manifest_json["oversized_chunk_count"] == sum(
        1 for chunk in result.chunks if chunk.oversized
    )
    assert len(chunks) == len(result.chunks)
    assert [chunk.chunk_id for chunk in chunks] == ["chunk_001", "chunk_002"]
    assert [list(chunk.embedding) for chunk in chunks] == [[0.1, 0.0], [0.0, 0.1]]
    assert sum(1 for chunk in chunks if chunk.is_oversized) == 1


async def test_store_rag_result_requires_existing_artifact(
    session_factory,
) -> None:
    document_id = uuid4()
    result = RagIndexingDraft(
        chunk_count=1,
        oversized_chunk_count=0,
        rag_manifest={"chunk_count": 1, "oversized_chunk_count": 0},
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="one",
                pdf_regions=[],
                line_regions=[],
            )
        ],
    )

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexed,
            )
        )
        await session.flush()

        with pytest.raises(ValueError, match="OCR artifact available"):
            await RAGRepository(session).store_rag_result(
                document_id=document_id,
                result=_embedded_result(result, [[0.1, 0.0]]),
            )

        artifact = await session.get(DocumentArtifact, document_id)
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert artifact is None
    assert chunks == []


@pytest.mark.parametrize(
    "artifact_kwargs",
    [
        {},
        {"annotated_pdf": b"%PDF-1.4 annotated"},
        {"ocr_markdown": ""},
        {"ocr_markdown": " \n\t"},
    ],
)
async def test_store_rag_result_requires_ocr_artifact_before_writes(
    session_factory,
    artifact_kwargs: dict,
) -> None:
    document_id = uuid4()
    result = RagIndexingDraft(
        chunk_count=1,
        oversized_chunk_count=0,
        rag_manifest={"chunk_count": 1, "oversized_chunk_count": 0},
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="one",
                pdf_regions=[],
                line_regions=[],
            )
        ],
    )

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexing_pending,
            )
        )
        session.add(DocumentArtifact(document_id=document_id, **artifact_kwargs))
        await session.flush()

        with pytest.raises(ValueError, match="OCR artifact available"):
            await RAGRepository(session).store_rag_result(
                document_id=document_id,
                result=_embedded_result(result, [[0.1, 0.0]]),
            )

        artifact = await session.get(DocumentArtifact, document_id)
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert artifact is not None
    assert artifact.rag_manifest_json is None
    assert chunks == []


async def test_store_rag_result_requires_ocr_blocks_before_writes(
    session_factory,
) -> None:
    document_id = uuid4()
    result = RagIndexingDraft(
        chunk_count=1,
        oversized_chunk_count=0,
        rag_manifest={"chunk_count": 1, "oversized_chunk_count": 0},
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="one",
                pdf_regions=[],
                line_regions=[],
            )
        ],
    )

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexing_pending,
            )
        )
        session.add(
            DocumentArtifact(
                document_id=document_id,
                ocr_markdown="OCR markdown",
                rag_manifest_json={"chunk_count": 99},
            )
        )
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="stale_chunk",
                text="Stale chunk.",
                search_text="stale chunk",
            )
        )
        await session.flush()

        with pytest.raises(ValueError, match="OCR blocks available"):
            await RAGRepository(session).store_rag_result(
                document_id=document_id,
                result=_embedded_result(result, [[0.1, 0.0]]),
            )

        artifact = await session.get(DocumentArtifact, document_id)
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert artifact is not None
    assert artifact.rag_manifest_json == {"chunk_count": 99}
    assert [chunk.chunk_id for chunk in chunks] == ["stale_chunk"]


async def test_store_rag_result_rejects_invalid_manifest_chunk_count_before_writes(
    session_factory,
) -> None:
    document_id = uuid4()
    result = RagIndexingDraft(
        chunk_count=1,
        oversized_chunk_count=0,
        rag_manifest={"chunk_count": 1, "oversized_chunk_count": 0},
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="one",
                pdf_regions=[],
                line_regions=[],
            )
        ],
    )
    invalid_result = RagEmbeddedIndexingDraft.model_construct(
        chunk_count=1,
        oversized_chunk_count=0,
        rag_manifest={"chunk_count": 2, "oversized_chunk_count": 0},
        chunks=_embedded_result(result, [[0.1, 0.0]]).chunks,
    )

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexed,
            )
        )

        with pytest.raises(ValidationError, match="rag_manifest chunk_count"):
            await RAGRepository(session).store_rag_result(
                document_id=document_id,
                result=invalid_result,
            )

        artifact = await session.get(DocumentArtifact, document_id)
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert artifact is None
    assert chunks == []


async def test_store_rag_result_rejects_invalid_manifest_oversized_count_before_writes(
    session_factory,
) -> None:
    document_id = uuid4()
    result = RagIndexingDraft(
        chunk_count=1,
        oversized_chunk_count=0,
        rag_manifest={"chunk_count": 1, "oversized_chunk_count": 0},
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="one",
                pdf_regions=[],
                line_regions=[],
            )
        ],
    )
    invalid_result = RagEmbeddedIndexingDraft.model_construct(
        chunk_count=1,
        oversized_chunk_count=0,
        rag_manifest={"chunk_count": 1, "oversized_chunk_count": 1},
        chunks=_embedded_result(result, [[0.1, 0.0]]).chunks,
    )

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexed,
            )
        )

        with pytest.raises(ValidationError, match="rag_manifest oversized_chunk_count"):
            await RAGRepository(session).store_rag_result(
                document_id=document_id,
                result=invalid_result,
            )

        artifact = await session.get(DocumentArtifact, document_id)
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert artifact is None
    assert chunks == []


async def test_store_rag_result_rejects_invalid_chunk_count_before_writes(
    session_factory,
) -> None:
    document_id = uuid4()
    result = RagIndexingDraft(
        chunk_count=1,
        oversized_chunk_count=0,
        rag_manifest={"chunk_count": 1, "oversized_chunk_count": 0},
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="one",
                pdf_regions=[],
                line_regions=[],
            )
        ],
    )
    invalid_result = RagEmbeddedIndexingDraft.model_construct(
        chunk_count=2,
        oversized_chunk_count=0,
        rag_manifest={"chunk_count": 2, "oversized_chunk_count": 0},
        chunks=_embedded_result(result, [[0.1, 0.0]]).chunks,
    )

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexed,
            )
        )

        with pytest.raises(ValidationError, match="chunk_count must match"):
            await RAGRepository(session).store_rag_result(
                document_id=document_id,
                result=invalid_result,
            )

        artifact = await session.get(DocumentArtifact, document_id)
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert artifact is None
    assert chunks == []


async def test_store_rag_result_rejects_old_independent_manifest_and_chunks_api(
    session_factory,
) -> None:
    document_id = uuid4()

    async with session_factory() as session:
        with pytest.raises(TypeError):
            await RAGRepository(session).store_rag_result(
                document_id=document_id,
                rag_manifest_json={"chunk_count": 2},
                chunks=[
                    RagChunkDraft(
                        chunk_id="chunk_001",
                        text="one",
                        pdf_regions=[],
                        line_regions=[],
                    )
                ],
                embeddings=[[0.1, 0.0]],
            )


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
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.indexed,
            )
        )
        await RAGRepository(session).replace_document_chunks(
            document_id=document_id,
            embedded_chunks=[
                _embedded_chunk(
                    RagChunkDraft(
                        chunk_id="chunk_001",
                        text="A persisted chunk.",
                        pdf_regions=[{"page_index": 2, "bbox_2d": [5, 6, 7, 8]}],
                        line_regions=[
                            {"page_index": 2, "bbox_2d": [1, 2, 3, 4]},
                            {"page_index": 2, "block_index": 4, "line_index": 5},
                        ],
                    )
                )
            ],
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
