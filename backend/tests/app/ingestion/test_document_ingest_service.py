from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from app.documents.enums import DocumentStatus
from app.documents.exceptions import (
    DocumentNotFoundError,
    DocumentOcrNotReadyError,
    DocumentPdfNotFoundError,
    DocumentRagRetryNotAllowedError,
    DocumentStatementExtractionNotResumableError,
)
from app.documents.models import Document, DocumentArtifact
from app.documents.pdf_uploads import ValidatedSourcePdf
from app.ingestion.ingest import DocumentIngestService
from app.projects.repository import ProjectsRepository


async def test_create_validated_document_uses_direct_new_membership_without_refresh(
    session_factory,
    app_factory,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, _ = await app_factory.create_project_with_document()
    for index in range(8):
        await app_factory.add_project_document(
            project_id,
            title=f"Existing {index}",
            with_ocr=False,
        )

    async def reject_generic_membership_path(*_args, **_kwargs) -> None:
        raise AssertionError("new documents must not scan existing memberships")

    monkeypatch.setattr(
        ProjectsRepository,
        "add_documents",
        reject_generic_membership_path,
    )
    async with session_factory() as session:

        async def reject_refresh(*_args, **_kwargs) -> None:
            raise AssertionError("new document and artifact rows must not be refreshed")

        monkeypatch.setattr(session, "refresh", reject_refresh)
        service = DocumentIngestService(session)
        source_pdf = ValidatedSourcePdf.from_bytes(
            pdf_bytes,
            filename="constant-work.pdf",
            title="Constant Work",
            max_size_bytes=service.settings.pdf_upload_max_bytes,
        )

        document = await service.create_validated_document_record(
            project_id=project_id,
            source_pdf=source_pdf,
        )
        await session.commit()

    assert document.created_at is not None
    assert document.updated_at is not None
    async with session_factory() as session:
        link_exists = await ProjectsRepository(session).has_document(
            project_id,
            UUID(str(document.id)),
        )
    assert link_exists is True


async def test_add_new_document_duplicate_is_a_relational_error(
    session_factory,
    app_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()

    async with session_factory() as session:
        with pytest.raises(IntegrityError):
            await ProjectsRepository(session).add_new_document(
                project_id,
                document_id,
            )
        await session.rollback()


async def test_failed_new_membership_rolls_back_document_and_artifact(
    session_factory,
    pdf_bytes: bytes,
) -> None:
    missing_project_id = uuid4()
    document_id = uuid4()

    async with session_factory() as session:
        service = DocumentIngestService(session)
        source_pdf = ValidatedSourcePdf.from_bytes(
            pdf_bytes,
            filename="rollback.pdf",
            title="Rollback",
            max_size_bytes=service.settings.pdf_upload_max_bytes,
        )
        with pytest.raises(IntegrityError):
            await service.create_validated_document_record(
                project_id=missing_project_id,
                document_id=document_id,
                source_pdf=source_pdf,
            )
        await session.rollback()

    async with session_factory() as session:
        assert await session.get(Document, document_id) is None
        assert await session.get(DocumentArtifact, document_id) is None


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
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_document(
        status=DocumentStatus.statement_failed
    )
    await app_factory.add_artifact(
        document_id,
        source_pdf=pdf_bytes,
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
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.indexed)
    await app_factory.add_artifact(
        document_id,
        source_pdf=pdf_bytes,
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
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_document(
        status=DocumentStatus.statement_failed
    )
    await app_factory.add_artifact(
        document_id,
        source_pdf=pdf_bytes,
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


async def test_mark_statement_extraction_pending_for_resume_starts_ocr_ready_document(
    session_factory,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.ocr_ready)
    await app_factory.add_artifact(
        document_id,
        source_pdf=pdf_bytes,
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
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_document(
        status=DocumentStatus.statements_pending
    )
    await app_factory.add_artifact(
        document_id,
        source_pdf=pdf_bytes,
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


async def test_concurrent_rag_retries_admit_exactly_one_transition(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_statement_ready_document(
        resolved_statements={
            "statements": [
                {
                    "index": 0,
                    "type": "Theorem",
                    "author_label": "1",
                    "statement": "Theorem 1.",
                }
            ]
        }
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.indexing_failed
        await session.commit()

    ready = 0
    ready_lock = asyncio.Lock()
    release = asyncio.Event()

    async def retry() -> Document:
        nonlocal ready
        async with session_factory() as session:
            async with ready_lock:
                ready += 1
                if ready == 2:
                    release.set()
            await release.wait()
            result = await DocumentIngestService(session).mark_rag_pending_for_retry(
                document_id
            )
            await session.commit()
            return result

    results = await asyncio.gather(retry(), retry(), return_exceptions=True)

    assert sum(isinstance(result, Document) for result in results) == 1
    assert (
        sum(isinstance(result, DocumentRagRetryNotAllowedError) for result in results)
        == 1
    )
    async with session_factory() as session:
        stored = await session.get(Document, document_id)
    assert stored is not None
    assert stored.status == DocumentStatus.chunks_pending
