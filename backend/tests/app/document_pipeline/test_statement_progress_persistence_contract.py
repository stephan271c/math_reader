from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import select

from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
    statement_extraction_progress,
)
from app.documents.repositories.artifacts import set_artifact_source_hashes
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.ingestion.statements import StatementExtractionService
from app.statement_index.models import DocumentStatement
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.extraction.statement_pipeline import StatementPipelineResult
from doc_processing.layout.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from doc_processing.reconciliation.contracts import RECONCILIATION_POLICY_VERSION
from doc_processing.reconciliation.observability import (
    ProofDecisionCounts,
    ReconciliationObservabilitySummary,
    StatementDecisionCounts,
)
from tests.app.factories import default_ocr_source_pdf
from tests.ocr_fixtures import canonical_ocr_payload


async def _seed_ocr_ready_document(session_factory, document_id) -> None:
    source_pdf = default_ocr_source_pdf()
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=15,
                checksum_sha256="a" * 64,
                status=DocumentStatus.ocr_ready,
            )
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=source_pdf,
            ocr_markdown="# Doc\n\nStatement text.",
            ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
        )
        set_artifact_source_hashes(artifact)
        pdf_line_index = build_pdf_line_index(source_pdf)
        artifact.pdf_line_index_json = pdf_line_index.to_payload()
        artifact.pdf_line_index_version = PDF_LINE_INDEX_VERSION
        artifact.pdf_line_index_source_pdf_sha256 = artifact.source_pdf_sha256
        session.add(artifact)
        await session.commit()


def _empty_pipeline_result() -> StatementPipelineResult:
    return StatementPipelineResult.from_pipeline_data(
        chunking={"chunk_count": 1},
        extraction={"processed": 1},
        enrichment={},
        resolved_statements={"statements": [], "summary": {}},
        reconciliation_summary=ReconciliationObservabilitySummary(
            policy_version=RECONCILIATION_POLICY_VERSION,
            statement_counts=StatementDecisionCounts(0, 0, 0, 0, 0),
            proof_counts=ProofDecisionCounts(0, 0, 0, 0, 0, 0, 0, 0),
        ),
    )


async def test_statement_progress_persistence_failure_is_best_effort(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_ocr_ready_document(session_factory, document_id)

    async def fail_update_statement_progress(self, *, document_id, progress):
        raise RuntimeError("progress persistence failed")

    async def fake_run_statement_pipeline_async(**kwargs):
        await kwargs["progress_callback"](0, 1)
        await kwargs["progress_callback"](1, 1)
        return _empty_pipeline_result()

    monkeypatch.setattr(
        DocumentPipelineStateService,
        "update_statement_progress",
        fail_update_statement_progress,
    )
    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    statement_count = await StatementExtractionService(
        session_factory
    ).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert statement_count == 0
        assert document.status == DocumentStatus.chunks_pending
        assert document.processing_progress_json is None
        statements = (
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        ).all()
        assert statements == []


async def test_statement_progress_update_missing_document_raises_typed_error(
    session_factory,
) -> None:
    async with session_factory() as session:
        with pytest.raises(DocumentPipelineDocumentMissing):
            await DocumentPipelineStateService(session).update_statement_progress(
                document_id=uuid4(),
                progress=statement_extraction_progress(completed=0, total=1),
            )
