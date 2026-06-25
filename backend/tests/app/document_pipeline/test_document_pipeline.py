from __future__ import annotations

import hashlib
import json
from uuid import uuid4

from sqlalchemy import select

from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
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
from app.statement_index.sanitization import AppResolvedStatements
from app.statement_index.service import StatementIndexService
from doc_processing.extraction.chunks import MarkdownChunk
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.retrieval.contracts import RAGChunkingConfig
from doc_processing.selection.source_hashes import AlignmentSourceSnapshot
from tests.app.factories import default_ocr_source_pdf
from tests.ocr_fixtures import canonical_ocr_payload
from tests.rag_fixtures import rag_chunking_source_fixture


def _canonical_json_sha256(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalized_extraction_payload(statement_text: str) -> dict:
    return {
        "source_file": "chunk_001.md",
        "model": "test-model",
        "usage": {},
        "finish_reason": "stop",
        "reasoning": [],
        "raw_response_chars": len(statement_text),
        "response": [
            {
                "type": "Theorem",
                "author_label": None,
                "system_number": None,
                "inferred": False,
                "statement": statement_text,
                "proof": None,
                "equations": [],
                "references": [],
            }
        ],
    }


async def _seed_document(
    session_factory,
    *,
    document_id,
    markdown: str,
    blocks: object,
    resolved_statements: dict | None = None,
    source_pdf: bytes | None = None,
    index_resolved_statements: bool = True,
) -> None:
    source_pdf = source_pdf if source_pdf is not None else default_ocr_source_pdf()
    async with session_factory() as session:
        document = Document(
            id=document_id,
            title="Doc",
            original_filename="doc.pdf",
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
                app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                    resolved_statements
                ),
                ocr_markdown=markdown,
            )
        await session.commit()


async def test_document_pipeline_service_stores_statement_outputs(
    session_factory, app_factory, monkeypatch
) -> None:
    source_markdown = "# Doc\n\nStatement text."
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown=source_markdown,
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        assert artifact.source_pdf is not None

    stored_statement_markdown: list[str] = []
    indexed_statement_markdown: list[str] = []
    stored_statement_payloads: list[dict] = []
    indexed_statement_payloads: list[dict] = []
    original_store_statement_success = (
        DocumentPipelineStateService.store_statement_success
    )
    original_replace_for_document = StatementIndexRepository.replace_for_document

    async def spy_store_statement_success(self, *args, **kwargs):
        app_resolved_statements = kwargs["app_resolved_statements"]
        assert isinstance(app_resolved_statements, AppResolvedStatements)
        stored_statement_markdown.append(kwargs["ocr_markdown"])
        stored_statement_payloads.append(app_resolved_statements.as_dict())
        return await original_store_statement_success(self, *args, **kwargs)

    async def spy_replace_for_document(self, *args, **kwargs):
        app_resolved_statements = kwargs["app_resolved_statements"]
        assert isinstance(app_resolved_statements, AppResolvedStatements)
        indexed_statement_markdown.append(kwargs["ocr_markdown"])
        indexed_statement_payloads.append(app_resolved_statements.as_dict())
        return await original_replace_for_document(self, *args, **kwargs)

    async def fake_run_statement_pipeline_async(**kwargs):
        assert kwargs["document_id"] == str(document_id)
        assert kwargs["markdown_text"] == source_markdown
        assert "ocr_blocks" not in kwargs
        assert "source_pdf" not in kwargs
        assert kwargs["layout_context"].bbox_index is not None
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
                        "part_file": "part_001.json",
                        "part_statement_index": 0,
                        "source_chunk": "chunk_001",
                        "source_offsets": {"start": 0, "end": 15},
                        "proof_source_offsets": None,
                        "debug_note": "drop me",
                    }
                ],
                "summary": {"statements_total": 1},
            },
        }

    monkeypatch.setattr(
        DocumentPipelineStateService,
        "store_statement_success",
        spy_store_statement_success,
    )
    monkeypatch.setattr(
        StatementIndexRepository,
        "replace_for_document",
        spy_replace_for_document,
    )
    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    service = StatementExtractionService(session_factory)
    result = await service.run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
    )

    projected_resolved_statements = {
        "statements": [
            {
                "index": 0,
                "type": "Theorem",
                "author_label": "1",
                "statement": "Statement text.",
            }
        ]
    }
    assert result["resolved_statements"] == projected_resolved_statements
    assert stored_statement_markdown == [source_markdown]
    assert indexed_statement_markdown == [source_markdown]
    assert stored_statement_payloads == [projected_resolved_statements]
    assert indexed_statement_payloads == [projected_resolved_statements]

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
        stored_statements = await StatementIndexService(session).list_by_document(
            document_id=document_id
        )
        assert stored_statements[0].statement_text == "Statement text."


async def test_document_pipeline_service_strips_nul_chars_from_statement_outputs(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="# Doc\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )

    async def fake_run_statement_pipeline_async(**kwargs):
        assert "ocr_blocks" not in kwargs
        assert "source_pdf" not in kwargs
        assert kwargs["layout_context"].bbox_index is not None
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
                        "references": [{"raw": "Bad\x00 ref", "resolved_index": 0}],
                        "used_by": [{"statement_index": 0, "note": "Used\x00 later"}],
                        "source_offsets": {"start": 0, "end": "bad\x00"},
                        "debug_note": "Bad\x00 debug",
                    },
                ],
                "summary": {"note": "bad\x00char"},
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
        stored = await StatementIndexService(session).list_by_document(
            document_id=document_id
        )
        assert stored[0].statement_text == "Statement text."
        assert stored[0].references == [0]
        assert stored[0].used_by == [0]
        assert not hasattr(stored[0], "source_offsets")
        assert not hasattr(stored[0], "debug_note")
        statement_row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        assert statement_row is not None
        assert (
            statement_row.source_resolved_statements_sha256
            == _canonical_json_sha256(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "1",
                            "statement": "Statement text.",
                            "references": [0],
                        },
                    ],
                }
            )
        )


async def test_document_pipeline_service_reports_and_clears_statement_progress(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="# Doc\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    observed_progress: list[dict | None] = []

    async def capture_progress() -> None:
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            observed_progress.append(document.processing_progress_json)

    async def fake_run_statement_pipeline_async(**kwargs):
        assert "ocr_blocks" not in kwargs
        assert "source_pdf" not in kwargs
        assert kwargs["layout_context"].bbox_index is not None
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
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="# Doc\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    cache = DocumentStatementExtractionCache(session_factory, document_id=document_id)
    chunk = MarkdownChunk(
        chunk_id="chunk_001",
        source_text="Statement text.",
        start=7,
        end=22,
        metadata={},
    )
    payload = _normalized_extraction_payload("Statement text.")

    await cache.store_part(run_key="a" * 64, chunk=chunk, payload=payload)
    updated_payload = _normalized_extraction_payload("Updated statement text.")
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
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="# Doc\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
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


async def test_pipeline_state_store_ocr_success_invalidates_downstream_outputs(
    session_factory,
) -> None:
    document_id = uuid4()
    resolved_statements = {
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
        markdown="old markdown",
        blocks=canonical_ocr_payload("old", index=1),
        resolved_statements=resolved_statements,
    )
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.rag_manifest_json = {"chunk_count": 1, "source": "old"}
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="chunk_001",
                text="Old chunk text.",
                search_text="old chunk text",
                statement_indices_json=[0],
            )
        )
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=1,
                alignment_json={"source_alignment_version": 1},
            )
        )
        await session.commit()

    async with session_factory() as session:
        source = AlignmentSourceSnapshot(
            markdown_text="new markdown",
            ocr_blocks=canonical_ocr_payload("new", index=1),
            source_pdf=default_ocr_source_pdf(),
        )
        document = await DocumentPipelineStateService(session).store_ocr_success(
            document_id=document_id,
            source=source,
        )
        await session.commit()
        assert document.status == DocumentStatus.ocr_ready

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
        alignment_pages = list(
            (
                await session.scalars(
                    select(DocumentAlignmentPage).where(
                        DocumentAlignmentPage.document_id == document_id
                    )
                )
            ).all()
        )

        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.ocr_ready
        assert document.processing_progress_json is None
        assert artifact.ocr_markdown == "new markdown"
        assert artifact.rag_manifest_json is None
        assert artifact.ocr_markdown_sha256 is not None
        assert artifact.ocr_blocks_sha256 is not None
        assert artifact.source_pdf_sha256 == source.source_hashes.source_pdf_sha256
        assert statements == []
        assert chunks == []
        assert alignment_pages == []


async def test_pipeline_state_store_ocr_success_inserts_missing_artifact_with_pdf(
    session_factory,
) -> None:
    document_id = uuid4()
    source_pdf = default_ocr_source_pdf()
    source = AlignmentSourceSnapshot(
        markdown_text="inserted markdown",
        ocr_blocks=canonical_ocr_payload("inserted", index=1),
        source_pdf=source_pdf,
    )
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=len(source_pdf),
                checksum_sha256=hashlib.sha256(source_pdf).hexdigest(),
                status=DocumentStatus.ocr_pending,
            )
        )
        await session.commit()

    async with session_factory() as session:
        await DocumentPipelineStateService(session).store_ocr_success(
            document_id=document_id,
            source=source,
        )
        await session.commit()

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        assert artifact.source_pdf == source_pdf
        assert artifact.ocr_markdown == source.markdown_text
        assert artifact.ocr_blocks_json == source.ocr_blocks
        assert artifact.source_pdf_sha256 == source.source_hashes.source_pdf_sha256
        assert artifact.ocr_markdown_sha256 == source.source_hashes.ocr_markdown_sha256
        assert artifact.ocr_blocks_sha256 == source.source_hashes.ocr_blocks_sha256


async def test_statement_rerun_clears_existing_rag_until_reindex(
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
        blocks=canonical_ocr_payload("New statement.", index=1),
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
        assert "ocr_blocks" not in kwargs
        assert "source_pdf" not in kwargs
        assert kwargs["layout_context"].bbox_index is not None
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
        assert artifact.rag_manifest_json is None
        assert [statement.statement_text for statement in statements] == [
            "New statement."
        ]
        assert chunks == []

        retrieval_results = await RetrievalService(
            session,
            allow_non_postgres_fallback=True,
        ).retrieve(
            query="old chunk",
            project_id=project_id,
            document_id=document_id,
            limit=1,
        )
        assert retrieval_results == []


async def test_document_pipeline_service_stores_rag_chunks(
    session_factory, monkeypatch
) -> None:
    document_id = uuid4()
    source_fixture = rag_chunking_source_fixture()
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=source_fixture.markdown,
        blocks=source_fixture.ocr_blocks,
        resolved_statements=source_fixture.resolved_statements,
        source_pdf=source_fixture.source_pdf,
    )

    monkeypatch.setattr(
        "app.rag.indexing.embed_texts",
        lambda texts, *, model_name: [[0.1] * 1024 for _ in texts],
    )

    service = RAGIndexingService(session_factory)
    result = await service.run_rag_chunking(
        document_id=document_id,
        config=RAGChunkingConfig(max_chars=120, min_chunk_chars=20),
    )

    assert result.chunk_count == 2
    assert result.rag_manifest["chunk_count"] == 2

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.scalar(
            select(DocumentArtifact).where(DocumentArtifact.document_id == document_id)
        )
        chunk_rows = list(
            (
                await session.scalars(
                    select(DocumentChunk)
                    .where(DocumentChunk.document_id == document_id)
                    .order_by(DocumentChunk.chunk_id)
                )
            ).all()
        )
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.indexed
        expected_chunker_config = {
            "max_chars": 120,
            "min_chunk_chars": 20,
        }
        expected_manifest = {
            "document_id": str(document_id),
            "chunker_version": "1",
            "chunker_config": expected_chunker_config,
            "chunk_count": 2,
            "oversized_chunk_count": 0,
            "statement_span_validation": {
                "accepted_count": 1,
                "skipped_count": 0,
                "match_kind_counts": {
                    "exact": 1,
                    "compact_whitespace": 0,
                    "fuzzy": 0,
                    "partial": 0,
                    "mismatch": 0,
                    "invalid_offsets": 0,
                },
                "skipped_examples": [],
            },
            "source_hashes": {
                "ocr_markdown_sha256": None,
                "ocr_blocks_sha256": None,
                "source_pdf_sha256": None,
            },
        }
        assert artifact.rag_manifest_json == expected_manifest
        assert [row.chunk_id for row in chunk_rows] == ["chunk_001", "chunk_002"]
        assert [row.text for row in chunk_rows] == [
            "# Section\n\nIntroductory text before the theorem statement.",
            (
                "Theorem 1. For every epsilon there exists delta.\n\n"
                "Closing paragraph after the theorem statement."
            ),
        ]
        assert [row.search_text for row in chunk_rows] == [
            "section introductory text before the theorem statement",
            (
                "theorem 1 for every epsilon there exists delta closing paragraph "
                "after the theorem statement"
            ),
        ]
        assert [row.chunker_version for row in chunk_rows] == ["1", "1"]
        assert [row.chunker_config_json for row in chunk_rows] == [
            expected_chunker_config,
            expected_chunker_config,
        ]

        intro_chunk, statement_chunk = chunk_rows
        assert intro_chunk.statement_indices_json == []
        assert intro_chunk.pdf_regions_json == []
        assert intro_chunk.line_regions_json == []

        assert statement_chunk.statement_indices_json == [3]
        assert statement_chunk.markdown_start_line == 5
        assert statement_chunk.markdown_end_line == 7
        assert statement_chunk.markdown_start_offset == 60
        assert statement_chunk.markdown_end_offset == 156
        assert statement_chunk.source_offsets == {"start": 60, "end": 156}
        assert statement_chunk.page_indices_json == [0]
        assert statement_chunk.page_start_index == 0
        assert statement_chunk.page_end_index == 0
        assert statement_chunk.pdf_regions_json == [source_fixture.expected_pdf_region]
        assert statement_chunk.line_regions_json == [
            source_fixture.expected_line_region
        ]


async def test_rag_chunking_allows_empty_statement_rows(
    session_factory, app_factory, monkeypatch
) -> None:
    statement = "Text with no extracted statements."
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown=statement,
        ocr_blocks_json=[],
    )

    def fake_run_rag_chunking(**kwargs):
        assert kwargs["document_id"] == str(document_id)
        assert kwargs["statement_records"] == []
        assert "resolved_payload" not in kwargs
        return {
            "chunk_count": 1,
            "rag_manifest": {
                "document_id": str(document_id),
                "chunk_count": 1,
            },
            "chunks": [
                {
                    "chunk_id": "chunk_001",
                    "text": "Chunk without statement attachments.",
                    "search_text": "chunk without statement attachments",
                    "pdf_regions": [],
                    "line_regions": [],
                    "statement_indices": [],
                }
            ],
        }

    monkeypatch.setattr("app.rag.indexing.run_rag_chunking", fake_run_rag_chunking)
    monkeypatch.setattr(
        "app.rag.indexing.embed_texts",
        lambda texts, *, model_name: [[0.1] * 1024 for _ in texts],
    )

    service = RAGIndexingService(session_factory)
    result = await service.run_rag_chunking(
        document_id=document_id,
        config=RAGChunkingConfig(max_chars=120),
    )

    assert result.chunk_count == 1


async def test_rag_indexing_releases_session_during_chunking_and_embedding(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    statement = "Theorem 1. Session boundaries stay short."
    resolved = {
        "statements": [
            {
                "index": 0,
                "type": "Theorem",
                "author_label": "1",
                "statement": statement,
                "markdown_start_offset": 0,
                "markdown_end_offset": len(statement),
                "pdf_regions": [],
            }
        ],
        "summary": {},
    }
    ocr_blocks = canonical_ocr_payload(statement)
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=statement,
        blocks=ocr_blocks,
        resolved_statements=resolved,
        source_pdf=default_ocr_source_pdf(),
    )

    class _TrackedSessionContext:
        def __init__(self, session_context, tracker) -> None:
            self._session_context = session_context
            self._tracker = tracker

        async def __aenter__(self):
            session = await self._session_context.__aenter__()
            self._tracker.active_count += 1
            return session

        async def __aexit__(self, *exc_info):
            try:
                return await self._session_context.__aexit__(*exc_info)
            finally:
                self._tracker.active_count -= 1

    class _TrackedSessionFactory:
        def __init__(self, factory) -> None:
            self._factory = factory
            self.active_count = 0

        def __call__(self):
            return _TrackedSessionContext(self._factory(), self)

    tracked_session_factory = _TrackedSessionFactory(session_factory)
    observed_active_counts: list[int] = []

    def fake_run_rag_chunking(**kwargs):
        observed_active_counts.append(tracked_session_factory.active_count)
        assert kwargs["document_id"] == str(document_id)
        assert kwargs["markdown_text"] == statement
        assert "resolved_payload" not in kwargs
        statement_records = kwargs["statement_records"]
        assert [record.statement_index for record in statement_records] == [0]
        assert statement_records[0].statement_text == statement
        assert "ocr_blocks" not in kwargs
        assert "source_pdf" not in kwargs
        assert kwargs["layout_context"].bbox_index is not None
        return {
            "chunk_count": 1,
            "rag_manifest": {
                "document_id": str(document_id),
                "chunk_count": 1,
            },
            "chunks": [
                {
                    "chunk_id": "chunk_001",
                    "text": "Persisted chunk text.",
                    "search_text": "persisted chunk text",
                    "pdf_regions": [],
                    "line_regions": [],
                }
            ],
        }

    def fake_embed_texts(texts, *, model_name):
        observed_active_counts.append(tracked_session_factory.active_count)
        assert texts == ["Persisted chunk text."]
        return [[0.2] * 1024]

    monkeypatch.setattr("app.rag.indexing.run_rag_chunking", fake_run_rag_chunking)
    monkeypatch.setattr("app.rag.indexing.embed_texts", fake_embed_texts)

    service = RAGIndexingService(tracked_session_factory)
    result = await service.run_rag_chunking(
        document_id=document_id,
        config=RAGChunkingConfig(max_chars=120),
    )

    assert result.chunk_count == 1
    assert observed_active_counts == [0, 0]
    assert tracked_session_factory.active_count == 0

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )

    assert document is not None
    assert artifact is not None
    assert chunk is not None
    assert document.status == DocumentStatus.indexed
    assert artifact.rag_manifest_json == {
        "document_id": str(document_id),
        "chunk_count": 1,
    }
    assert chunk.text == "Persisted chunk text."
