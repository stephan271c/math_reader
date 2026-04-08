from __future__ import annotations

from uuid import uuid4

from sqlalchemy import select

from app.models.document import Document, DocumentArtifact, DocumentChunk
from app.models.enums import DocumentStatus
from app.services.document_pipeline import DocumentPipelineService
from doc_processing.document_pipeline.contracts import RAGChunkingConfig, StatementPipelineConfig


async def _seed_document(
    session_factory,
    *,
    document_id,
    markdown: str,
    blocks: dict,
    resolved_statements: dict | None = None,
) -> None:
    async with session_factory() as session:
        document = Document(
            id=document_id,
            title="Doc",
            original_filename="doc.pdf",
            content_type="application/pdf",
            file_size=15,
            checksum_sha256="a" * 64,
            status=DocumentStatus.ocr_ready,
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=b"%PDF-1.4 fake",
            ocr_markdown=markdown,
            ocr_blocks_json=blocks,
            resolved_statements_json=resolved_statements,
        )
        session.add(document)
        session.add(artifact)
        await session.commit()


async def test_document_pipeline_service_stores_statement_outputs(session_factory, monkeypatch) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown="# Doc\n\nStatement text.",
        blocks={"pages": [[{"index": 1, "content": "Statement text."}]]},
    )

    async def fake_run_statement_pipeline_async(**kwargs):
        assert kwargs["document_id"] == str(document_id)
        return {
            "chunking": {"chunk_count": 1},
            "extraction": {"processed": 1},
            "enrichment": {"statements_total": 1},
            "resolved_statements": {"statements": [{"index": 0, "statement": "Statement text."}], "summary": {}},
            "statement_highlights": [{"statement_index": 0, "highlight_regions": []}],
        }

    monkeypatch.setattr(
        "app.services.document_pipeline.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    service = DocumentPipelineService(session_factory)
    result = await service.run_statement_pipeline(
        document_id=document_id,
        config=StatementPipelineConfig(),
    )

    assert result["resolved_statements"]["statements"][0]["statement"] == "Statement text."

    async with session_factory() as session:
        artifact = await session.scalar(
            select(DocumentArtifact).where(DocumentArtifact.document_id == document_id)
        )
        document = await session.get(Document, document_id)
        assert artifact is not None
        assert document is not None
        assert artifact.resolved_statements_json == result["resolved_statements"]
        assert artifact.statement_highlights_json == result["statement_highlights"]
        assert document.status == DocumentStatus.chunks_pending


async def test_document_pipeline_service_stores_rag_chunks(session_factory) -> None:
    document_id = uuid4()
    statement = "Theorem 1. For every epsilon there exists delta."
    markdown = "\n".join(
        [
            "# Section",
            "",
            "Introductory text before the theorem statement.",
            "",
            statement,
            "",
            "Closing paragraph after the theorem statement.",
            "",
        ]
    )
    start = markdown.index(statement)
    resolved = {
        "statements": [
            {
                "index": 3,
                "statement": statement,
                "document_offsets": {"start": start, "end": start + len(statement)},
                "highlight_regions": [
                    {
                        "page_index": 0,
                        "block_index": 2,
                        "global_block_index": 2,
                        "bbox_2d": [0.0, 0.1, 0.9, 0.2],
                    }
                ],
            }
        ],
        "summary": {},
    }
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        blocks={"pages": [[{"index": 2, "content": statement}]]},
        resolved_statements=resolved,
    )

    service = DocumentPipelineService(session_factory)
    result = await service.run_rag_chunking(
        document_id=document_id,
        config=RAGChunkingConfig(model="test-model", max_chars=120, min_chunk_chars=20),
    )

    assert result["chunk_count"] >= 1

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.scalar(
            select(DocumentArtifact).where(DocumentArtifact.document_id == document_id)
        )
        chunk_rows = list(
            (
                await session.scalars(
                    select(DocumentChunk).where(DocumentChunk.document_id == document_id)
                )
            ).all()
        )
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.indexed
        assert artifact.rag_manifest_json is not None
        assert artifact.rag_manifest_json["chunk_count"] == len(chunk_rows)
        assert chunk_rows
        assert any(
            row.metadata_json and row.metadata_json.get("bbox_regions")
            for row in chunk_rows
        )
