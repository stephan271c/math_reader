from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import select

from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.ingestion.statements import StatementExtractionService
from app.statement_index.models import DocumentStatement
from doc_processing.extraction.contracts import StatementPipelineConfig
from tests.ocr_fixtures import canonical_ocr_payload


async def _seed_ocr_ready_document(session_factory, document_id) -> None:
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                content_type="application/pdf",
                file_size=15,
                checksum_sha256="a" * 64,
                status=DocumentStatus.ocr_ready,
            )
        )
        session.add(
            DocumentArtifact(
                document_id=document_id,
                source_pdf=b"%PDF-1.4 fake",
                ocr_markdown="# Doc\n\nStatement text.",
                ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
            )
        )
        await session.commit()


async def test_statement_progress_persistence_failure_aborts_statement_storage(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_ocr_ready_document(session_factory, document_id)

    async def fail_update_statement_progress(self, *, document_id, progress):
        raise RuntimeError("progress persistence failed")

    async def fake_run_statement_pipeline_async(**kwargs):
        await kwargs["progress_callback"](0, 1)
        pytest.fail("statement extraction should abort on progress failure")

    monkeypatch.setattr(
        DocumentPipelineStateService,
        "update_statement_progress",
        fail_update_statement_progress,
    )
    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    with pytest.raises(RuntimeError, match="progress persistence failed"):
        await StatementExtractionService(session_factory).run_statement_extraction(
            document_id=document_id,
            config=StatementPipelineConfig(),
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.ocr_ready
        assert document.processing_progress_json is None
        statements = (
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        ).all()
        assert statements == []
