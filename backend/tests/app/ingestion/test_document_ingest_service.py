from __future__ import annotations

from uuid import uuid4

import pytest

from app.documents.enums import DocumentStatus
from app.documents.exceptions import (
    DocumentNotFoundError,
    DocumentOcrNotReadyError,
    DocumentPdfNotFoundError,
    DocumentStatementExtractionNotResumableError,
)
from app.documents.models import Document
from app.ingestion.ingest import DocumentIngestService


async def test_mark_ocr_pending_for_retry_requires_existing_document(
    session_factory,
) -> None:
    async with session_factory() as session:
        with pytest.raises(DocumentNotFoundError):
            await DocumentIngestService(session).mark_ocr_pending_for_retry(uuid4())


async def test_mark_ocr_pending_for_retry_requires_source_pdf(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        title="Broken Document",
        original_filename="broken.pdf",
        status=DocumentStatus.failed,
    )

    async with session_factory() as session:
        with pytest.raises(DocumentPdfNotFoundError):
            await DocumentIngestService(session).mark_ocr_pending_for_retry(document_id)


async def test_mark_ocr_pending_for_retry_updates_failed_document(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.failed)
    await app_factory.add_artifact(document_id, source_pdf=b"%PDF retry")

    async with session_factory() as session:
        document = await DocumentIngestService(session).mark_ocr_pending_for_retry(
            document_id
        )
        await session.commit()

    assert document.status == DocumentStatus.ocr_pending
    async with session_factory() as session:
        stored = await session.get(Document, document_id)
    assert stored is not None
    assert stored.status == DocumentStatus.ocr_pending


async def test_record_ocr_enqueue_failure_marks_document_failed(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.ocr_pending)

    async with session_factory() as session:
        document = await DocumentIngestService(session).record_ocr_enqueue_failure(
            document_id
        )
        await session.commit()

    assert document.status == DocumentStatus.failed


async def test_mark_statement_extraction_pending_for_resume_requires_existing_document(
    session_factory,
) -> None:
    async with session_factory() as session:
        with pytest.raises(DocumentNotFoundError):
            await DocumentIngestService(
                session
            ).mark_statement_extraction_pending_for_resume(uuid4())


async def test_mark_statement_extraction_pending_for_resume_requires_ocr_markdown(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        status=DocumentStatus.statement_failed
    )
    await app_factory.add_artifact(
        document_id,
        source_pdf=b"%PDF source",
        ocr_markdown=" \n\t",
        ocr_blocks_json=[],
    )

    async with session_factory() as session:
        with pytest.raises(DocumentOcrNotReadyError):
            await DocumentIngestService(
                session
            ).mark_statement_extraction_pending_for_resume(document_id)

        stored = await session.get(Document, document_id)
        assert stored is not None
        assert stored.status == DocumentStatus.statement_failed


async def test_mark_statement_extraction_pending_for_resume_rejects_non_resumable_status(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.indexed)
    await app_factory.add_artifact(
        document_id,
        source_pdf=b"%PDF source",
        ocr_markdown="# OCR\n\nStatement text.",
        ocr_blocks_json=[],
    )

    async with session_factory() as session:
        with pytest.raises(DocumentStatementExtractionNotResumableError):
            await DocumentIngestService(
                session
            ).mark_statement_extraction_pending_for_resume(document_id)


async def test_mark_statement_extraction_pending_for_resume_updates_failed_document(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        status=DocumentStatus.statement_failed
    )
    await app_factory.add_artifact(
        document_id,
        source_pdf=b"%PDF source",
        ocr_markdown="# OCR\n\nStatement text.",
        ocr_blocks_json=[],
    )

    async with session_factory() as session:
        preparation = await DocumentIngestService(
            session
        ).mark_statement_extraction_pending_for_resume(document_id)
        await session.commit()

    assert preparation.should_enqueue is True
    assert preparation.document.status == DocumentStatus.statements_pending


async def test_mark_statement_extraction_pending_for_resume_is_idempotent_when_pending(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        status=DocumentStatus.statements_pending
    )
    await app_factory.add_artifact(
        document_id,
        source_pdf=b"%PDF source",
        ocr_markdown="# OCR\n\nStatement text.",
        ocr_blocks_json=[],
    )

    async with session_factory() as session:
        preparation = await DocumentIngestService(
            session
        ).mark_statement_extraction_pending_for_resume(document_id)

    assert preparation.should_enqueue is False
    assert preparation.document.status == DocumentStatus.statements_pending


async def test_record_statement_extraction_enqueue_failure_marks_statement_failed(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        status=DocumentStatus.statements_pending
    )

    async with session_factory() as session:
        document = await DocumentIngestService(
            session
        ).record_statement_extraction_enqueue_failure(document_id)
        await session.commit()

    assert document.status == DocumentStatus.statement_failed
