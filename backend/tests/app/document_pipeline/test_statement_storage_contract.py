from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.document_pipeline.state import (
    DocumentPipelineStateService,
    StatementPublicationStateStaleError,
    StatementPublicationSourceStaleError,
)
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement
from app.statement_index.sanitization import AppResolvedStatements

OCR_MARKDOWN = "Lemma 1. A.\nProof of Lemma 1.\n\nTheorem 2. By Lemma 1, B."


def _resolved_payload() -> dict:
    theorem = "Theorem 2. By Lemma 1, B."
    theorem_start = OCR_MARKDOWN.index(theorem)
    return {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "system_number": "1",
                "statement": "Lemma 1. A.",
                "proof": "Proof of Lemma 1.",
                "part_file": "chunk_001.json",
                "part_statement_index": 0,
                "source_chunk": "chunk_001",
                "source_offsets": {"start": 0, "end": 11},
                "markdown_start_offset": 0,
                "markdown_end_offset": 11,
                "pdf_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                "line_regions": [{"page_index": 0, "block_index": 0, "line_index": 1}],
                "proof_markdown_start_offset": 12,
                "proof_markdown_end_offset": 29,
                "proof_pdf_regions": [{"page_index": 0, "bbox_2d": [1, 5, 3, 6]}],
                "proof_line_regions": [
                    {"page_index": 0, "block_index": 0, "line_index": 2}
                ],
                "equations": ["1.1"],
                "references": [],
            },
            {
                "index": 1,
                "type": "Theorem",
                "author_label": "2",
                "system_number": "2",
                "statement": "Theorem 2. By Lemma 1, B.",
                "markdown_start_offset": theorem_start,
                "markdown_end_offset": theorem_start + len(theorem),
                "references": [0],
            },
        ],
        "summary": {"statements_total": 2},
    }


def _app_resolved(payload: dict[str, Any]) -> AppResolvedStatements:
    return AppResolvedStatements.from_pipeline_payload(payload)


def _pending_document(document_id):
    return Document(
        id=document_id,
        pipeline_generation_id=uuid4(),
        title="Doc",
        original_filename="doc.pdf",
        status=DocumentStatus.statements_pending,
    )


def _current_alignment_page(document: Document, *, ocr_revision: int):
    return DocumentAlignmentPage(
        document_id=document.id,
        page_index=0,
        alignment_version=10,
        pipeline_generation_id=document.pipeline_generation_id,
        ocr_revision=ocr_revision,
        alignment_build_id=uuid4(),
        alignment_json={
            "version": 6,
            "mappings": [
                {
                    "markdown_start": 0,
                    "markdown_end": len(OCR_MARKDOWN),
                    "global_pdf_line_index": None,
                    "page_index": 0,
                    "inferred_bbox": [1.0, 2.0, 90.0, 20.0],
                }
            ],
        },
    )


async def test_statement_state_storage_requires_existing_artifact(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        document = _pending_document(document_id)
        session.add(document)
        await session.flush()

        with pytest.raises(ValueError, match="OCR artifact available"):
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=_app_resolved({"statements": []}),
                ocr_markdown=OCR_MARKDOWN,
                expected_ocr_revision=0,
                expected_generation_id=document.pipeline_generation_id,
            )

        artifact = await session.get(DocumentArtifact, document_id)

    assert artifact is None


async def test_statement_state_storage_requires_ocr_artifact_before_writes(
    session_factory,
) -> None:
    """Invalid OCR artifacts catch destructive statement writes after validation."""
    document_id = uuid4()
    async with session_factory() as session:
        document = _pending_document(document_id)
        document.processing_progress_json = {"phase": "statement_extraction"}
        session.add(document)
        session.add(DocumentArtifact(document_id=document_id, ocr_markdown=" \n\t"))
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="stale_chunk",
                text="Stale chunk.",
                search_text="stale chunk",
                markdown_start_offset=0,
                markdown_end_offset=1,
                statement_part_memberships_json=[],
            )
        )
        await session.flush()

        with pytest.raises(ValueError, match="OCR artifact available"):
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=_app_resolved(_resolved_payload()),
                ocr_markdown=OCR_MARKDOWN,
                expected_ocr_revision=0,
                expected_generation_id=document.pipeline_generation_id,
            )

        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        statements = (
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        ).all()
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert document is not None
    assert artifact is not None
    assert document.status == DocumentStatus.statements_pending
    assert document.processing_progress_json == {"phase": "statement_extraction"}
    assert statements == []
    assert [chunk.chunk_id for chunk in chunks] == ["stale_chunk"]


async def test_statement_state_storage_rejects_stale_ocr_revision_before_writes(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        document = _pending_document(document_id)
        session.add(document)
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=b"%PDF-1.4 source",
            ocr_markdown=OCR_MARKDOWN,
            ocr_blocks_json=[],
            ocr_revision=2,
        )
        session.add(artifact)
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="stale_chunk",
                text="Stale chunk.",
                search_text="stale chunk",
                markdown_start_offset=0,
                markdown_end_offset=1,
                statement_part_memberships_json=[],
            )
        )
        await session.flush()

        with pytest.raises(
            StatementPublicationSourceStaleError,
            match="current OCR revision",
        ):
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=_app_resolved(_resolved_payload()),
                ocr_markdown="Different OCR markdown.",
                expected_ocr_revision=1,
                expected_generation_id=document.pipeline_generation_id,
            )

        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        statements = (
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        ).all()
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert document is not None
    assert artifact is not None
    assert document.status == DocumentStatus.statements_pending
    assert statements == []
    assert [chunk.chunk_id for chunk in chunks] == ["stale_chunk"]


async def test_statement_state_storage_rejects_older_revision_with_same_text(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        document = _pending_document(document_id)
        session.add(document)
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=b"%PDF-1.4 current",
            ocr_markdown=OCR_MARKDOWN,
            ocr_blocks_json=[],
            ocr_revision=3,
        )
        session.add(artifact)
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="current_chunk",
                text="Current chunk.",
                search_text="current chunk",
                markdown_start_offset=0,
                markdown_end_offset=1,
                statement_part_memberships_json=[],
            )
        )
        await session.flush()

        with pytest.raises(StatementPublicationSourceStaleError):
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=_app_resolved(_resolved_payload()),
                ocr_markdown=OCR_MARKDOWN,
                expected_ocr_revision=2,
                expected_generation_id=document.pipeline_generation_id,
            )

        chunk_ids = list(
            await session.scalars(
                select(DocumentChunk.chunk_id).where(
                    DocumentChunk.document_id == document_id
                )
            )
        )

    assert chunk_ids == ["current_chunk"]


async def test_statement_state_storage_claims_matching_source_and_replaces_outputs(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        document = _pending_document(document_id)
        document.processing_progress_json = {"phase": "statement_extraction"}
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=b"%PDF-1.4 current",
            ocr_markdown=OCR_MARKDOWN,
            ocr_blocks_json=[],
            ocr_revision=1,
            pdf_line_index_version=2,
            pdf_line_index_json={
                "pages": [{"page_index": 0, "width": 100.0, "height": 100.0}],
                "lines": [],
            },
        )
        session.add_all(
            [
                document,
                artifact,
                _current_alignment_page(document, ocr_revision=1),
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="stale_chunk",
                    text="Stale chunk.",
                    search_text="stale chunk",
                    markdown_start_offset=0,
                    markdown_end_offset=1,
                    statement_part_memberships_json=[],
                ),
            ]
        )
        await session.flush()

        await DocumentPipelineStateService(session).store_statement_success(
            document_id=document_id,
            app_resolved_statements=_app_resolved(_resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
            expected_ocr_revision=artifact.ocr_revision,
            expected_generation_id=document.pipeline_generation_id,
        )

        statements = list(
            await session.scalars(
                select(DocumentStatement)
                .where(DocumentStatement.document_id == document_id)
                .order_by(DocumentStatement.statement_index)
            )
        )
        chunks = list(
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        )

    assert [statement.statement_text for statement in statements] == [
        "Lemma 1. A.",
        "Theorem 2. By Lemma 1, B.",
    ]
    assert chunks == []
    assert document.status == DocumentStatus.chunks_pending
    assert document.processing_progress_json is None


async def test_late_same_generation_statement_delivery_preserves_current_rag_work(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        document = _pending_document(document_id)
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=b"%PDF-1.4 source",
            ocr_markdown=OCR_MARKDOWN,
            ocr_blocks_json=[],
            ocr_revision=1,
            pdf_line_index_version=2,
            pdf_line_index_json={
                "pages": [{"page_index": 0, "width": 100.0, "height": 100.0}],
                "lines": [],
            },
        )
        session.add_all(
            [document, artifact, _current_alignment_page(document, ocr_revision=1)]
        )
        await session.flush()
        generation_id = document.pipeline_generation_id
        await session.commit()

    initial_reads = {"a": asyncio.Event(), "b": asyncio.Event()}
    releases = {"a": asyncio.Event(), "b": asyncio.Event()}

    async def publish(label: str, statements: AppResolvedStatements) -> None:
        async with session_factory() as session:
            status = await session.scalar(
                select(Document.status).where(Document.id == document_id)
            )
        assert status == DocumentStatus.statements_pending
        initial_reads[label].set()
        await releases[label].wait()
        async with session_factory() as session:
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                expected_generation_id=generation_id,
                app_resolved_statements=statements,
                ocr_markdown=OCR_MARKDOWN,
                expected_ocr_revision=1,
            )
            await session.commit()

    delivery_a = asyncio.create_task(publish("a", _app_resolved(_resolved_payload())))
    delivery_b = asyncio.create_task(publish("b", _app_resolved({"statements": []})))
    await asyncio.gather(initial_reads["a"].wait(), initial_reads["b"].wait())

    releases["a"].set()
    await delivery_a
    run_token = uuid4()
    progress = {
        "phase": "embedding",
        "completed": 1,
        "total": 2,
    }
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        document.status = DocumentStatus.indexing_pending
        document.processing_progress_json = progress
        document.rag_indexing_state = RAGIndexingState.active
        document.rag_indexing_run_token = run_token
        document.rag_embedding_plan_key = "p" * 64
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="current-checkpoint",
                text="Current chunk.",
                search_text="current chunk",
                markdown_start_offset=0,
                markdown_end_offset=1,
                statement_part_memberships_json=[],
                embedding=[1.0, 0.0],
            )
        )
        await session.commit()

    releases["b"].set()
    with pytest.raises(StatementPublicationStateStaleError):
        await delivery_b

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        statement_indices = list(
            await session.scalars(
                select(DocumentStatement.statement_index)
                .where(DocumentStatement.document_id == document_id)
                .order_by(DocumentStatement.statement_index)
            )
        )
        chunks = list(
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        )

    assert document is not None
    assert artifact is not None
    assert statement_indices == [0, 1]
    assert [chunk.chunk_id for chunk in chunks] == ["current-checkpoint"]
    assert chunks[0].embedding is not None
    assert document.status == DocumentStatus.indexing_pending
    assert document.processing_progress_json == progress
    assert document.rag_indexing_state == RAGIndexingState.active
    assert document.rag_indexing_run_token == run_token
    assert document.rag_embedding_plan_key == "p" * 64


async def test_stale_statement_publication_loses_to_same_markdown_new_geometry(
    session_factory,
    monkeypatch,
) -> None:
    """Two sessions deterministically prove the OCR revision claim owns writes."""

    document_id = uuid4()
    async with session_factory() as session:
        document = _pending_document(document_id)
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=b"%PDF-1.4 source",
            ocr_markdown=OCR_MARKDOWN,
            ocr_blocks_json=[{"type": "old_geometry"}],
            ocr_revision=1,
        )
        stale_ocr_revision = artifact.ocr_revision
        session.add_all([document, artifact])
        await session.commit()

    claim_reached = asyncio.Event()
    resume_claim = asyncio.Event()
    original_claim = DocumentPipelineStateService._claim_statement_publication_source

    async def paused_claim(self, *, document_id, expected_ocr_revision):
        claim_reached.set()
        await resume_claim.wait()
        return await original_claim(
            self,
            document_id=document_id,
            expected_ocr_revision=expected_ocr_revision,
        )

    monkeypatch.setattr(
        DocumentPipelineStateService,
        "_claim_statement_publication_source",
        paused_claim,
    )

    async def publish_stale_result() -> None:
        async with session_factory() as session:
            with pytest.raises(StatementPublicationSourceStaleError):
                await DocumentPipelineStateService(session).store_statement_success(
                    document_id=document_id,
                    app_resolved_statements=_app_resolved(_resolved_payload()),
                    ocr_markdown=OCR_MARKDOWN,
                    expected_ocr_revision=stale_ocr_revision,
                    expected_generation_id=document.pipeline_generation_id,
                )

    stale_publication = asyncio.create_task(publish_stale_result())
    await claim_reached.wait()
    async with session_factory() as replacement_session:
        current_document = await replacement_session.get(Document, document_id)
        current_artifact = await replacement_session.get(DocumentArtifact, document_id)
        assert current_document is not None
        assert current_artifact is not None
        current_artifact.ocr_blocks_json = [{"type": "new_geometry"}]
        current_artifact.ocr_revision += 1
        current_document.status = DocumentStatus.indexed
        replacement_session.add(
            DocumentStatement(
                document_id=document_id,
                statement_index=99,
                statement_type="Statement",
                system_number="100",
                statement_text="Newer statement.",
                markdown_start_offset=0,
                markdown_end_offset=1,
            )
        )
        replacement_session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="newer_chunk",
                text="Newer chunk.",
                search_text="newer chunk",
                markdown_start_offset=0,
                markdown_end_offset=1,
                statement_part_memberships_json=[],
            )
        )
        await replacement_session.commit()

    resume_claim.set()
    await stale_publication

    async with session_factory() as session:
        current_document = await session.get(Document, document_id)
        current_artifact = await session.get(DocumentArtifact, document_id)
        statement_indices = list(
            await session.scalars(
                select(DocumentStatement.statement_index).where(
                    DocumentStatement.document_id == document_id
                )
            )
        )
        chunk_ids = list(
            await session.scalars(
                select(DocumentChunk.chunk_id).where(
                    DocumentChunk.document_id == document_id
                )
            )
        )

    assert current_document is not None
    assert current_artifact is not None
    assert current_artifact.ocr_markdown == OCR_MARKDOWN
    assert current_artifact.ocr_revision == stale_ocr_revision + 1
    assert current_document.status == DocumentStatus.indexed
    assert statement_indices == [99]
    assert chunk_ids == ["newer_chunk"]
