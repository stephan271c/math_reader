from __future__ import annotations

import hashlib
import json
from typing import Any
from uuid import uuid4

import pymupdf
import pytest
from sqlalchemy import select

from app.documents.models import (
    Document,
    DocumentArtifact,
    DocumentStatementExtractionPart,
)
from app.ingestion.extraction_cache import DocumentStatementExtractionCache
from app.rag.models import DocumentChunk
from app.rag.retrieval import RetrievalService
from app.statement_index.models import DocumentStatement
from app.documents.enums import DocumentStatus
from app.rag.indexing import RAGIndexingService
from app.ingestion.statements import StatementExtractionService
from app.projects.models import Project, ProjectDocument
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.service import StatementIndexService
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.extraction.statement_pipeline import MarkdownChunk
from doc_processing.layout.pdf_line_index import build_pdf_line_index
from doc_processing.retrieval.contracts import RAGChunkingConfig


def _canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


async def _seed_document(
    session_factory,
    *,
    document_id,
    markdown: str,
    blocks: dict,
    resolved_statements: dict | None = None,
    source_pdf: bytes = b"%PDF-1.4 fake",
    index_resolved_statements: bool = True,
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
            source_pdf=source_pdf,
            ocr_markdown=markdown,
            ocr_blocks_json=blocks,
        )
        session.add(document)
        session.add(artifact)
        await session.flush()
        if resolved_statements is not None and index_resolved_statements:
            await StatementIndexRepository(session).replace_for_document(
                document_id=document_id,
                resolved_statements_json=resolved_statements,
            )
        await session.commit()


async def test_document_pipeline_service_stores_statement_outputs(
    session_factory, monkeypatch
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown="# Doc\n\nStatement text.",
        blocks={"pages": [[{"index": 1, "content": "Statement text."}]]},
    )

    async def fake_run_statement_pipeline_async(**kwargs):
        assert kwargs["document_id"] == str(document_id)
        assert kwargs["source_pdf"] == b"%PDF-1.4 fake"
        return {
            "chunking": {"chunk_count": 1},
            "extraction": {"processed": 1},
            "enrichment": {"statements_total": 1},
            "resolved_statements": {
                "statements": [
                    {
                        "index": 0,
                        "type": "Theorem",
                        "author_label": "1",
                        "statement": "Statement text.",
                        "programmatic_references": [{"raw": "Theorem 1"}],
                        "reference_audit": {"programmatic_only_total": 1},
                    }
                ],
                "summary": {
                    "statements_total": 1,
                    "programmatic_reference_total": 1,
                },
            },
        }

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    service = StatementExtractionService(session_factory)
    result = await service.run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
    )

    assert (
        result["resolved_statements"]["statements"][0]["statement"] == "Statement text."
    )
    assert (
        "programmatic_references" not in result["resolved_statements"]["statements"][0]
    )
    assert "reference_audit" not in result["resolved_statements"]["statements"][0]
    assert result["resolved_statements"]["summary"] == {"statements_total": 1}

    async with session_factory() as session:
        artifact = await session.scalar(
            select(DocumentArtifact).where(DocumentArtifact.document_id == document_id)
        )
        document = await session.get(Document, document_id)
        assert artifact is not None
        assert document is not None
        assert document.status == DocumentStatus.chunks_pending
        statement_row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        assert statement_row is not None
        assert statement_row.statement_index == 0
        assert statement_row.statement_text == "Statement text."
        stored_payload = await StatementIndexService(session).get_resolved_payload(
            document_id=document_id
        )
        assert stored_payload["statements"][0]["statement"] == "Statement text."


async def test_document_pipeline_service_strips_nul_chars_from_statement_outputs(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown="# Doc\n\nStatement text.",
        blocks={"pages": [[{"index": 1, "content": "Statement text."}]]},
    )

    async def fake_run_statement_pipeline_async(**kwargs):
        return {
            "chunking": {"chunk_count": 1},
            "extraction": {"processed": 1},
            "enrichment": {"statements_total": 1},
            "resolved_statements": {
                "statements": [
                    {
                        "index": 0,
                        "type": "The\x00orem",
                        "author_label": "1\x00",
                        "statement": "Statement\x00 text.",
                        "references": [{"raw": "Bad\x00 ref"}],
                        "used_by": [{"note": "Used\x00 later"}],
                        "programmatic_references": [{"raw": "Bad\x00 programmatic"}],
                        "reference_audit": {"programmatic_only_total": 1},
                    }
                ],
                "summary": {"note": "bad\x00char", "programmatic_reference_total": 1},
            },
        }

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    await StatementExtractionService(session_factory).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
    )

    async with session_factory() as session:
        stored = await StatementIndexService(session).get_resolved_payload(
            document_id=document_id
        )
        assert stored["statements"][0]["statement"] == "Statement text."
        assert stored["statements"][0]["references"] == []
        assert stored["statements"][0]["used_by"] == []
        assert "programmatic_references" not in stored["statements"][0]
        assert "reference_audit" not in stored["statements"][0]
        statement_row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        assert statement_row is not None
        expected_sanitized_payload = {
            "statements": [
                {
                    "index": 0,
                    "type": "Theorem",
                    "author_label": "1",
                    "statement": "Statement text.",
                    "references": [{"raw": "Bad ref"}],
                    "used_by": [{"note": "Used later"}],
                }
            ],
            "summary": {"note": "badchar"},
        }
        assert statement_row.source_resolved_statements_sha256 == (
            _canonical_json_sha256(expected_sanitized_payload)
        )


async def test_document_pipeline_service_reports_and_clears_statement_progress(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown="# Doc\n\nStatement text.",
        blocks={"pages": [[{"index": 1, "content": "Statement text."}]]},
    )
    observed_progress: list[dict | None] = []

    async def capture_progress() -> None:
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            observed_progress.append(document.processing_progress_json)

    async def fake_run_statement_pipeline_async(**kwargs):
        progress_callback = kwargs["progress_callback"]
        await progress_callback(0, 3)
        await capture_progress()
        await progress_callback(2, 3)
        await capture_progress()
        return {
            "chunking": {"chunk_count": 3},
            "extraction": {"processed": 2},
            "enrichment": {"statements_total": 1},
            "resolved_statements": {
                "statements": [
                    {
                        "index": 0,
                        "type": "Theorem",
                        "author_label": "1",
                        "statement": "Statement text.",
                    }
                ],
                "summary": {},
            },
        }

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    await StatementExtractionService(session_factory).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
    )

    assert observed_progress == [
        {
            "phase": "statement_extraction",
            "completed": 0,
            "total": 3,
            "unit": "parts",
            "message": None,
        },
        {
            "phase": "statement_extraction",
            "completed": 2,
            "total": 3,
            "unit": "parts",
            "message": None,
        },
    ]
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.chunks_pending
        assert document.processing_progress_json is None


async def test_statement_extraction_cache_persists_and_loads_matching_parts(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown="# Doc\n\nStatement text.",
        blocks={"pages": [[{"index": 1, "content": "Statement text."}]]},
    )
    cache = DocumentStatementExtractionCache(session_factory, document_id=document_id)
    chunk = MarkdownChunk(
        chunk_id="chunk_001",
        source_text="Statement text.",
        start=7,
        end=22,
        metadata={},
    )
    payload = {
        "source_file": "chunk_001.md",
        "response": [{"statement": "Statement text."}],
    }

    await cache.store_part(run_key="a" * 64, chunk=chunk, payload=payload)
    updated_payload = {
        "source_file": "chunk_001.md",
        "response": [{"statement": "Updated statement text."}],
    }
    await cache.store_part(
        run_key="a" * 64,
        chunk=chunk,
        payload=updated_payload,
    )

    async with session_factory() as session:
        row = await session.get(
            DocumentStatementExtractionPart,
            (document_id, "a" * 64, "chunk_001"),
        )
        assert row is not None
        assert row.payload_json == updated_payload

    cached = await cache.load_parts(run_key="a" * 64, chunks=[chunk])

    assert cached == {"chunk_001": updated_payload}


async def test_statement_extraction_cache_ignores_stale_chunk_source(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown="# Doc\n\nStatement text.",
        blocks={"pages": [[{"index": 1, "content": "Statement text."}]]},
    )
    cache = DocumentStatementExtractionCache(session_factory, document_id=document_id)
    original_chunk = MarkdownChunk(
        chunk_id="chunk_001",
        source_text="Statement text.",
        start=7,
        end=22,
        metadata={},
    )
    changed_chunk = MarkdownChunk(
        chunk_id="chunk_001",
        source_text="Changed statement text.",
        start=7,
        end=30,
        metadata={},
    )

    await cache.store_part(
        run_key="b" * 64,
        chunk=original_chunk,
        payload={"source_file": "chunk_001.md", "response": []},
    )

    cached = await cache.load_parts(run_key="b" * 64, chunks=[changed_chunk])

    assert cached == {}


async def test_statement_rerun_keeps_existing_rag_available_until_reindex(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    old_payload = {
        "statements": [
            {
                "index": 0,
                "type": "Theorem",
                "author_label": "1",
                "statement": "Old statement.",
            }
        ],
        "summary": {},
    }
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown="# Doc\n\nNew statement.",
        blocks={"pages": [[{"index": 1, "content": "New statement."}]]},
        resolved_statements=old_payload,
    )
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.rag_manifest_json = {"chunk_count": 1, "source": "old"}
        session.add(Project(id=project_id, name="Project"))
        session.add(ProjectDocument(project_id=project_id, document_id=document_id))
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="chunk_001",
                text="Old chunk text.",
                search_text="old chunk text",
                statement_indices_json=[0],
                embedding=[1.0, 0.0],
            )
        )
        await session.commit()

    async def fake_run_statement_pipeline_async(**kwargs):
        return {
            "chunking": {"chunk_count": 1},
            "extraction": {"processed": 1},
            "enrichment": {"statements_total": 1},
            "resolved_statements": {
                "statements": [
                    {
                        "index": 0,
                        "type": "Theorem",
                        "author_label": "1",
                        "statement": "New statement.",
                    }
                ],
                "summary": {},
            },
        }

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    await StatementExtractionService(session_factory).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        statements = list(
            (
                await session.scalars(
                    select(DocumentStatement).where(
                        DocumentStatement.document_id == document_id
                    )
                )
            ).all()
        )
        chunks = list(
            (
                await session.scalars(
                    select(DocumentChunk).where(
                        DocumentChunk.document_id == document_id
                    )
                )
            ).all()
        )

        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.chunks_pending
        assert artifact.rag_manifest_json == {"chunk_count": 1, "source": "old"}
        assert [statement.statement_text for statement in statements] == [
            "New statement."
        ]
        assert [(chunk.chunk_id, chunk.text) for chunk in chunks] == [
            ("chunk_001", "Old chunk text.")
        ]

        retrieval_results = await RetrievalService(session).retrieve(
            query="old chunk",
            project_id=project_id,
            document_id=document_id,
            limit=1,
        )
        assert [(item.chunk_id, item.text) for item in retrieval_results] == [
            ("chunk_001", "Old chunk text.")
        ]


async def test_document_pipeline_service_stores_rag_chunks(
    session_factory, monkeypatch
) -> None:
    document_id = uuid4()
    statement = "Theorem 1. For every epsilon there exists delta."
    document = pymupdf.open()
    page = document.new_page(width=360, height=400)
    page.insert_text((48, 72), statement, fontsize=12)
    source_pdf = document.tobytes()
    document.close()
    line_index = build_pdf_line_index(source_pdf)
    assert line_index is not None
    statement_line = line_index["lines"][0]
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
                "type": "Theorem",
                "author_label": "1",
                "statement": statement,
                "document_offsets": {"start": start, "end": start + len(statement)},
                "highlight_regions": [],
            }
        ],
        "summary": {},
    }
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        blocks={
            "pages": [
                [
                    {
                        "index": 2,
                        "content": statement,
                        "bbox_2d": statement_line["bbox_2d"],
                    }
                ]
            ]
        },
        resolved_statements=resolved,
        source_pdf=source_pdf,
    )

    monkeypatch.setattr(
        "app.rag.indexing.embed_texts",
        lambda texts: [[0.1] * 1024 for _ in texts],
    )

    service = RAGIndexingService(session_factory)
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
                    select(DocumentChunk).where(
                        DocumentChunk.document_id == document_id
                    )
                )
            ).all()
        )
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.indexed
        assert artifact.rag_manifest_json is not None
        assert artifact.rag_manifest_json["chunk_count"] == len(chunk_rows)
        assert chunk_rows
        assert any(row.pdf_regions_json for row in chunk_rows)
        assert any(row.line_regions_json for row in chunk_rows)
        assert all(row.chunker_config_json for row in chunk_rows)
        assert all(row.search_text for row in chunk_rows)


async def test_rag_chunking_fails_without_statement_rows(
    session_factory, monkeypatch
) -> None:
    document_id = uuid4()
    statement = "Theorem 1. Stale artifact JSON must not be used."
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=statement,
        blocks={"pages": []},
    )

    monkeypatch.setattr(
        "app.rag.indexing.embed_texts",
        lambda texts: [[0.1] * 1024 for _ in texts],
    )

    service = RAGIndexingService(session_factory)
    with pytest.raises(ValueError, match="does not have resolved statements available"):
        await service.run_rag_chunking(
            document_id=document_id,
            config=RAGChunkingConfig(model="test-model", max_chars=120),
        )
