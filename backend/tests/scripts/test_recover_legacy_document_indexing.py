from __future__ import annotations

from typing import cast
from uuid import uuid4

import pymupdf
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.core.config import Settings
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.extraction.contracts import NormalizedExtractionPayload
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import build_pdf_line_index
from scripts.maintenance.recover_legacy_document import (
    LegacyDocument,
    LegacyExtractionPart,
    RecoveryProjection,
    apply_recovery,
    normalize_legacy_document,
)
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime
from tests.ocr_fixtures import canonical_ocr_payload
from tests.postgres_support import PostgresTestDatabase


def _source_pdf(line: str) -> bytes:
    document = pymupdf.open()
    try:
        page = document.new_page(width=612, height=792)
        page.insert_text((48, 72), line, fontsize=11)
        return document.tobytes()
    finally:
        document.close()


async def test_recovery_replaces_an_indexed_generation_through_embeddings(
    postgres_database: PostgresTestDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.maintenance.recover_legacy_document as recovery_module

    session_factory = async_sessionmaker(
        postgres_database.engine,
        expire_on_commit=False,
    )
    create_async_engine = recovery_module.create_async_engine

    def create_schema_engine(*args, **kwargs):
        connect_args = dict(kwargs.pop("connect_args", {}))
        connect_args["server_settings"] = {
            "search_path": f"{postgres_database.schema},public"
        }
        connect_args["statement_cache_size"] = 0
        return create_async_engine(*args, connect_args=connect_args, **kwargs)

    monkeypatch.setattr(recovery_module, "create_async_engine", create_schema_engine)
    raw_markdown = r"Lemma 1. The scalar lies in $\mathbb { C }$."
    visible_line = r"Lemma 1. The scalar lies in $\mathbb{C}$."
    source_pdf = _source_pdf(visible_line)
    document_id = uuid4()
    old_generation = uuid4()
    legacy = normalize_legacy_document(
        LegacyDocument(
            document_id=document_id,
            title="Recovered normalized source",
            original_filename="recovered.pdf",
            source_pdf=source_pdf,
            ocr_content=CanonicalOcrContent(
                markdown=raw_markdown,
                blocks=canonical_ocr_payload(raw_markdown),
            ),
            extraction_parts=(
                LegacyExtractionPart(
                    chunk_id="part-1",
                    source_start=0,
                    source_end=len(raw_markdown),
                    payload=cast(
                        NormalizedExtractionPayload,
                        {"model": "saved-model", "response": []},
                    ),
                ),
            ),
            tex_source_archive=None,
            tex_source_sha256=None,
        )
    )
    assert legacy.ocr_content.markdown == visible_line
    improved_statement = r"Lemma 1. The scalar is an element of $\mathbb{C}$."
    statements = AppResolvedStatements.from_pipeline_payload(
        {
            "statements": [
                {
                    "index": 0,
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1",
                    "statement": improved_statement,
                    "statement_text_origin": "tex",
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(visible_line),
                    "references": [],
                }
            ]
        }
    )
    projection = RecoveryProjection(
        pdf_line_index=build_pdf_line_index(source_pdf),
        statements=statements,
        raw_payload={"resolved_statements": statements.as_dict()},
        pipeline_statement_count=1,
        unlocated_statement_count=0,
        omitted_proof_count=0,
    )

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                pipeline_generation_id=old_generation,
                title=legacy.title,
                original_filename=legacy.original_filename,
                status=DocumentStatus.indexed,
                rag_indexing_state=RAGIndexingState.completed,
                rag_indexing_run_token=uuid4(),
                rag_embedding_plan_key="old-plan",
            )
        )
        session.add(
            DocumentArtifact(
                document_id=document_id,
                source_pdf=source_pdf,
                ocr_markdown="Old OCR source.",
                ocr_blocks_json=canonical_ocr_payload("Old OCR source."),
                ocr_revision=1,
            )
        )
        session.add(
            DocumentStatement(
                document_id=document_id,
                statement_index=99,
                statement_type="Old",
                author_label=None,
                system_number="99",
                statement_text="Old statement.",
                proof_text=None,
                markdown_start_offset=0,
                markdown_end_offset=4,
                proof_markdown_start_offset=None,
                proof_markdown_end_offset=None,
            )
        )
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="old_chunk",
                text="Old OCR source.",
                search_text="old ocr source",
                markdown_start_offset=0,
                markdown_end_offset=4,
                statement_part_memberships_json=[],
                embedding=[0.0] * 1024,
            )
        )
        await session.commit()
        target_url = postgres_database.url.set(
            drivername="postgresql+asyncpg"
        ).render_as_string(hide_password=False)

    settings = Settings(
        _env_file=None,
        database_url=target_url,
        pgvector_dimensions=1024,
        app_rag_chunk_max_chars=24,
        app_rag_min_chunk_chars=0,
    )
    applied = await apply_recovery(
        target_database_url=target_url,
        legacy=legacy,
        projection=projection,
        settings=settings,
        embedding_runtime=StubEmbeddingRuntime(),
    )

    assert applied.extracted_statements == 1
    assert applied.published_statements == 1
    assert applied.chunks > 0
    assert applied.embedded_chunks == applied.chunks
    assert applied.status is DocumentStatus.indexed

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        [statement] = (
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        ).all()
        chunks = (
            await session.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_id)
            )
        ).all()
        alignment_revisions = set(
            (
                await session.scalars(
                    select(DocumentAlignmentPage.ocr_revision).where(
                        DocumentAlignmentPage.document_id == document_id
                    )
                )
            ).all()
        )

    assert document is not None
    assert document.pipeline_generation_id != old_generation
    assert document.status is DocumentStatus.indexed
    assert document.rag_indexing_state is RAGIndexingState.completed
    assert artifact is not None
    assert artifact.ocr_markdown == visible_line
    assert alignment_revisions == {artifact.ocr_revision}
    assert statement.statement_index == 0
    assert statement.statement_text == improved_statement
    assert (
        artifact.ocr_markdown[
            statement.markdown_start_offset : statement.markdown_end_offset
        ]
        != statement.statement_text
    )
    assert all(chunk.embedding is not None for chunk in chunks)
    assert all(chunk.search_text.strip() for chunk in chunks)
    assert any(
        chunk.markdown_start_offset <= statement.markdown_start_offset
        and statement.markdown_end_offset <= chunk.markdown_end_offset
        for chunk in chunks
    )
