from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.document_pipeline.state import (
    DocumentPipelineStateService,
    StatementPublicationSourceStaleError,
)
from app.documents.repositories.artifacts import set_artifact_source_hashes
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.selection.source_hashes import ArtifactSourceDigests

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
        title="Doc",
        original_filename="doc.pdf",
        file_size=15,
        checksum_sha256="a" * 64,
        status=DocumentStatus.statements_pending,
    )


def _artifact_source(artifact: DocumentArtifact) -> ArtifactSourceDigests:
    return ArtifactSourceDigests(
        ocr_markdown_sha256=artifact.ocr_markdown_sha256,
        ocr_blocks_sha256=artifact.ocr_blocks_sha256,
        source_pdf_sha256=artifact.source_pdf_sha256,
    )


NULL_SOURCE = ArtifactSourceDigests(
    ocr_markdown_sha256=None,
    ocr_blocks_sha256=None,
    source_pdf_sha256=None,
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
                expected_source=NULL_SOURCE,
                expected_pipeline_generation_id=document.pipeline_generation_id,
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
            )
        )
        await session.flush()

        with pytest.raises(ValueError, match="OCR artifact available"):
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=_app_resolved(_resolved_payload()),
                ocr_markdown=OCR_MARKDOWN,
                expected_source=NULL_SOURCE,
                expected_pipeline_generation_id=document.pipeline_generation_id,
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
    assert artifact.rag_manifest_json is None
    assert statements == []
    assert [chunk.chunk_id for chunk in chunks] == ["stale_chunk"]


async def test_statement_state_storage_rejects_markdown_mismatch_before_writes(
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
            rag_manifest_json={"chunk_count": 1},
        )
        set_artifact_source_hashes(artifact)
        session.add(artifact)
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="stale_chunk",
                text="Stale chunk.",
                search_text="stale chunk",
            )
        )
        await session.flush()

        with pytest.raises(
            StatementPublicationSourceStaleError,
            match="current OCR source hashes",
        ):
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=_app_resolved(_resolved_payload()),
                ocr_markdown="Different OCR markdown.",
                expected_source=ArtifactSourceDigests(
                    ocr_markdown_sha256="d" * 64,
                    ocr_blocks_sha256=artifact.ocr_blocks_sha256,
                    source_pdf_sha256=artifact.source_pdf_sha256,
                ),
                expected_pipeline_generation_id=document.pipeline_generation_id,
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
    assert artifact.rag_manifest_json == {"chunk_count": 1}
    assert statements == []
    assert [chunk.chunk_id for chunk in chunks] == ["stale_chunk"]


async def test_statement_state_storage_rejects_source_pdf_mismatch_before_writes(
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
            rag_manifest_json={"chunk_count": 1},
        )
        set_artifact_source_hashes(artifact)
        session.add(artifact)
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="current_chunk",
                text="Current chunk.",
                search_text="current chunk",
            )
        )
        await session.flush()

        with pytest.raises(StatementPublicationSourceStaleError):
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=_app_resolved(_resolved_payload()),
                ocr_markdown=OCR_MARKDOWN,
                expected_source=ArtifactSourceDigests(
                    ocr_markdown_sha256=artifact.ocr_markdown_sha256,
                    ocr_blocks_sha256=artifact.ocr_blocks_sha256,
                    source_pdf_sha256="f" * 64,
                ),
                expected_pipeline_generation_id=document.pipeline_generation_id,
            )

        chunk_ids = list(
            await session.scalars(
                select(DocumentChunk.chunk_id).where(
                    DocumentChunk.document_id == document_id
                )
            )
        )

    assert artifact.rag_manifest_json == {"chunk_count": 1}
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
            rag_manifest_json={"chunk_count": 1},
        )
        set_artifact_source_hashes(artifact)
        session.add_all(
            [
                document,
                artifact,
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="stale_chunk",
                    text="Stale chunk.",
                    search_text="stale chunk",
                ),
            ]
        )
        await session.flush()

        await DocumentPipelineStateService(session).store_statement_success(
            document_id=document_id,
            app_resolved_statements=_app_resolved(_resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
            expected_source=_artifact_source(artifact),
            expected_pipeline_generation_id=document.pipeline_generation_id,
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
    assert artifact.rag_manifest_json is None
    assert document.status == DocumentStatus.chunks_pending
    assert document.processing_progress_json is None


async def test_stale_statement_publication_loses_to_same_markdown_new_geometry(
    session_factory,
    monkeypatch,
) -> None:
    """Two sessions deterministically prove the three-hash claim owns writes."""

    document_id = uuid4()
    async with session_factory() as session:
        document = _pending_document(document_id)
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=b"%PDF-1.4 source",
            ocr_markdown=OCR_MARKDOWN,
            ocr_blocks_json=[{"type": "old_geometry"}],
        )
        set_artifact_source_hashes(artifact)
        stale_source = _artifact_source(artifact)
        session.add_all([document, artifact])
        await session.commit()

    claim_reached = asyncio.Event()
    resume_claim = asyncio.Event()
    original_claim = DocumentPipelineStateService._claim_statement_publication_source

    async def paused_claim(self, *, document_id, expected_source):
        claim_reached.set()
        await resume_claim.wait()
        return await original_claim(
            self,
            document_id=document_id,
            expected_source=expected_source,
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
                    expected_source=stale_source,
                    expected_pipeline_generation_id=document.pipeline_generation_id,
                )

    stale_publication = asyncio.create_task(publish_stale_result())
    await claim_reached.wait()
    async with session_factory() as replacement_session:
        current_document = await replacement_session.get(Document, document_id)
        current_artifact = await replacement_session.get(DocumentArtifact, document_id)
        assert current_document is not None
        assert current_artifact is not None
        current_artifact.ocr_blocks_json = [{"type": "new_geometry"}]
        current_artifact.rag_manifest_json = {"revision": "new"}
        set_artifact_source_hashes(current_artifact)
        current_document.status = DocumentStatus.indexed
        replacement_session.add(
            DocumentStatement(
                document_id=document_id,
                statement_index=99,
                statement_type="Statement",
                system_number="100",
                statement_text="Newer statement.",
            )
        )
        replacement_session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="newer_chunk",
                text="Newer chunk.",
                search_text="newer chunk",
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
    assert current_artifact.ocr_blocks_sha256 != stale_source.ocr_blocks_sha256
    assert current_artifact.rag_manifest_json == {"revision": "new"}
    assert current_document.status == DocumentStatus.indexed
    assert statement_indices == [99]
    assert chunk_ids == ["newer_chunk"]
