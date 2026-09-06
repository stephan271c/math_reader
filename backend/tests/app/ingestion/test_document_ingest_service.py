from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

import pytest
from sqlalchemy import null, update
from sqlalchemy.exc import IntegrityError

from app.core.config import get_settings
from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.enums import DocumentStatus
from app.documents.exceptions import (
    DocumentNotFoundError,
    DocumentOcrNotReadyError,
    DocumentOcrRetryNotAllowedError,
    DocumentPdfNotFoundError,
    DocumentStatementExtractionNotResumableError,
)
from app.documents.models import Document, DocumentArtifact, DocumentTexSourceCheckpoint
from app.documents.pdf_uploads import ValidatedSourcePdf
from app.ingestion.ingest import DocumentIngestService
from app.ingestion.tex_source import stage_document_tex_source_checkpoint
from app.projects.repository import ProjectsRepository
from app.rag.ownership import RAGWorkRepository
from tests.app.extraction_reference_fixtures import emergency_extraction_reference
from doc_processing.layout.artifacts.pdf_line_index import PDF_LINE_INDEX_VERSION
from doc_processing.arxiv import ArxivSourceFetch, ArxivSourceMagicType


def _ingest(session, session_factory) -> DocumentIngestService:
    del session_factory
    return DocumentIngestService(session)


async def _store_migration_shaped_absent_line_index(
    session_factory,
    document_id: UUID,
) -> None:
    async with session_factory() as session:
        await session.execute(
            update(DocumentArtifact)
            .where(DocumentArtifact.document_id == document_id)
            .values(
                pdf_line_index_json=null(),
                pdf_line_index_version=null(),
            )
        )
        await session.commit()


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

    async with session_factory() as session:

        async def reject_refresh(*_args, **_kwargs) -> None:
            raise AssertionError("new document and artifact rows must not be refreshed")

        monkeypatch.setattr(session, "refresh", reject_refresh)
        service = _ingest(session, session_factory)
        settings = get_settings()
        source_pdf = ValidatedSourcePdf.from_bytes(
            pdf_bytes,
            filename="constant-work.pdf",
            title="Constant Work",
            max_size_bytes=settings.pdf_upload_max_bytes,
        )

        document = await service.create_validated_document_record(
            project_id=project_id,
            source_pdf=source_pdf,
            ocr_auto_process_on_upload=settings.ocr_auto_process_on_upload,
        )
        await session.commit()

    assert {"created_at", "updated_at"}.isdisjoint(Document.__table__.columns.keys())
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
        service = _ingest(session, session_factory)
        settings = get_settings()
        source_pdf = ValidatedSourcePdf.from_bytes(
            pdf_bytes,
            filename="rollback.pdf",
            title="Rollback",
            max_size_bytes=settings.pdf_upload_max_bytes,
        )
        with pytest.raises(IntegrityError):
            await service.create_validated_document_record(
                project_id=missing_project_id,
                document_id=document_id,
                source_pdf=source_pdf,
                ocr_auto_process_on_upload=settings.ocr_auto_process_on_upload,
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
            await _ingest(session, session_factory).mark_ocr_pending_for_retry(uuid4())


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
            await _ingest(session, session_factory).mark_ocr_pending_for_retry(
                document_id
            )


@pytest.mark.parametrize("line_index_state", ["current", "absent", "partial"])
async def test_mark_ocr_pending_for_retry_updates_failed_document(
    session_factory,
    app_factory,
    pdf_bytes: bytes,
    line_index_state: str,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.failed)
    await app_factory.add_artifact(
        document_id,
        source_pdf=pdf_bytes,
        ocr_markdown="# Existing OCR",
        ocr_blocks_json=[],
    )
    if line_index_state == "absent":
        await _store_migration_shaped_absent_line_index(session_factory, document_id)
    elif line_index_state == "partial":
        async with session_factory() as session:
            await session.execute(
                update(DocumentArtifact)
                .where(DocumentArtifact.document_id == document_id)
                .values(pdf_line_index_version=null())
            )
            await session.commit()

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        if line_index_state == "current":
            assert artifact.pdf_line_index_json is not None
            assert artifact.pdf_line_index_version == PDF_LINE_INDEX_VERSION
        elif line_index_state == "absent":
            assert artifact.pdf_line_index_json is None
            assert artifact.pdf_line_index_version is None
        else:
            assert artifact.pdf_line_index_json is not None
            assert artifact.pdf_line_index_version is None
        preparation = await _ingest(
            session, session_factory
        ).mark_ocr_pending_for_retry(document_id)
        await session.commit()

    assert preparation.should_enqueue is True
    assert preparation.document.status == DocumentStatus.ocr_pending
    async with session_factory() as session:
        stored = await session.get(Document, document_id)
    assert stored is not None
    assert stored.status == DocumentStatus.ocr_pending


async def test_mark_ocr_pending_for_retry_starts_uploaded_document(
    session_factory,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.uploaded)
    await app_factory.add_artifact(document_id, source_pdf=pdf_bytes)

    async with session_factory() as session:
        preparation = await _ingest(
            session, session_factory
        ).mark_ocr_pending_for_retry(document_id)
        await session.commit()

    assert preparation.should_enqueue is True
    assert preparation.document.status == DocumentStatus.ocr_pending


@pytest.mark.parametrize(
    "status",
    [
        DocumentStatus.ocr_ready,
        DocumentStatus.statements_ready,
        DocumentStatus.statement_failed,
        DocumentStatus.indexing_failed,
        DocumentStatus.indexed,
    ],
)
@pytest.mark.parametrize("line_index_state", ["absent", "older_complete"])
async def test_mark_ocr_pending_for_retry_repairs_legacy_settled_document(
    session_factory,
    app_factory,
    status: DocumentStatus,
    line_index_state: str,
) -> None:
    document_id = await app_factory.create_document(status=status)
    await app_factory.add_artifact(document_id, source_pdf=b"%PDF legacy retry")
    if line_index_state == "absent":
        await _store_migration_shaped_absent_line_index(session_factory, document_id)
    else:
        async with session_factory() as session:
            await session.execute(
                update(DocumentArtifact)
                .where(DocumentArtifact.document_id == document_id)
                .values(
                    pdf_line_index_json={"legacy": "complete"},
                    pdf_line_index_version=PDF_LINE_INDEX_VERSION - 1,
                )
            )
            await session.commit()

    async with session_factory() as session:
        preparation = await _ingest(
            session, session_factory
        ).mark_ocr_pending_for_retry(document_id)
        await session.commit()

    assert preparation.should_enqueue is True
    assert preparation.document.status == DocumentStatus.ocr_pending


async def test_mark_ocr_pending_for_retry_returns_pending_without_second_enqueue(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.ocr_pending)
    await app_factory.add_artifact(document_id, source_pdf=b"%PDF retry")
    await _store_migration_shaped_absent_line_index(session_factory, document_id)

    async with session_factory() as session:
        preparation = await _ingest(
            session, session_factory
        ).mark_ocr_pending_for_retry(document_id)

    assert preparation.should_enqueue is False
    assert preparation.document.status == DocumentStatus.ocr_pending


async def test_mark_ocr_pending_for_retry_rejects_nonretryable_status(
    session_factory,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.ocr_ready)
    await app_factory.add_artifact(
        document_id,
        source_pdf=pdf_bytes,
        ocr_markdown="# Current OCR",
        ocr_blocks_json=[],
    )

    async with session_factory() as session:
        with pytest.raises(DocumentOcrRetryNotAllowedError):
            await _ingest(session, session_factory).mark_ocr_pending_for_retry(
                document_id
            )


@pytest.mark.parametrize(
    "status",
    [
        DocumentStatus.statements_pending,
        DocumentStatus.chunks_pending,
        DocumentStatus.indexing_pending,
    ],
)
async def test_mark_ocr_pending_for_retry_rejects_legacy_absence_in_ineligible_status(
    session_factory,
    app_factory,
    status: DocumentStatus,
) -> None:
    document_id = await app_factory.create_document(status=status)
    await app_factory.add_artifact(document_id, source_pdf=b"%PDF legacy retry")
    await _store_migration_shaped_absent_line_index(session_factory, document_id)

    async with session_factory() as session:
        with pytest.raises(DocumentOcrRetryNotAllowedError):
            await _ingest(session, session_factory).mark_ocr_pending_for_retry(
                document_id
            )


async def test_record_ocr_enqueue_failure_marks_document_failed(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.ocr_pending)

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
        assert stored is not None
        stored.statement_extraction_config_reference_json = (
            emergency_extraction_reference().to_task_arg()
        )
        document = await _ingest(session, session_factory).record_ocr_enqueue_failure(
            document_id,
            expected_generation_id=stored.pipeline_generation_id,
        )
        await session.commit()

    assert document.status == DocumentStatus.failed
    assert document.statement_extraction_config_reference_json is None


async def test_mark_statement_extraction_pending_for_resume_requires_existing_document(
    session_factory,
) -> None:
    async with session_factory() as session:
        with pytest.raises(DocumentNotFoundError):
            await _ingest(
                session, session_factory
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
            await _ingest(
                session, session_factory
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
            await _ingest(
                session, session_factory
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
        preparation = await _ingest(
            session, session_factory
        ).mark_statement_extraction_pending_for_resume(
            document_id,
            extraction_config_reference=emergency_extraction_reference(),
        )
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
        preparation = await _ingest(
            session, session_factory
        ).mark_statement_extraction_pending_for_resume(
            document_id,
            extraction_config_reference=emergency_extraction_reference(),
        )
        await session.commit()

    assert preparation.should_enqueue is True
    assert preparation.document.status == DocumentStatus.statements_pending


@pytest.mark.parametrize(
    "metadata_state",
    ["absent", "partial", "stale_version"],
)
async def test_mark_statement_extraction_pending_for_resume_rejects_stale_line_index(
    session_factory,
    app_factory,
    pdf_bytes: bytes,
    metadata_state: str,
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
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        if metadata_state == "absent":
            artifact.pdf_line_index_json = None
            artifact.pdf_line_index_version = None
        elif metadata_state == "partial":
            artifact.pdf_line_index_version = None
        elif metadata_state == "stale_version":
            assert artifact.pdf_line_index_version is not None
            artifact.pdf_line_index_version += 1
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(DocumentOcrNotReadyError):
            await _ingest(
                session, session_factory
            ).mark_statement_extraction_pending_for_resume(document_id)
        stored = await session.get(Document, document_id)

    assert stored is not None
    assert stored.status == DocumentStatus.statement_failed


async def test_mark_statement_extraction_pending_for_resume_republishes_when_pending(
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
        document = await session.get(Document, document_id)
        assert document is not None
        document.statement_extraction_config_reference_json = (
            emergency_extraction_reference().to_task_arg()
        )
        await session.commit()

    async with session_factory() as session:
        preparation = await _ingest(
            session, session_factory
        ).mark_statement_extraction_pending_for_resume(document_id)

    assert preparation.should_enqueue is True
    assert preparation.document.status == DocumentStatus.statements_pending


async def test_mark_statement_extraction_pending_does_not_republish_active_lease(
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
        document = await session.get(Document, document_id)
        assert document is not None
        assert await DocumentPipelineStateService(
            session
        ).claim_statement_extraction_task(
            document_id=document_id,
            expected_generation_id=document.pipeline_generation_id,
            celery_task_id="active-statement-task",
            lease_seconds=90,
        )
        await session.commit()

    async with session_factory() as session:
        preparation = await DocumentIngestService(
            session
        ).mark_statement_extraction_pending_for_resume(document_id)

    assert preparation.should_enqueue is False
    assert preparation.document.statement_extraction_task_id == (
        "active-statement-task"
    )


async def test_record_statement_extraction_enqueue_failure_marks_statement_failed(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        status=DocumentStatus.statements_pending
    )

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
        assert stored is not None
        stored.statement_extraction_config_reference_json = (
            emergency_extraction_reference().to_task_arg()
        )
        await stage_document_tex_source_checkpoint(
            session,
            document_id=document_id,
            expected_generation_id=stored.pipeline_generation_id,
            source=ArxivSourceFetch.downloaded(
                rb"\documentclass{article}",
                magic_type=ArxivSourceMagicType.tex,
            ),
        )
        document = await _ingest(
            session, session_factory
        ).record_statement_extraction_enqueue_failure(
            document_id,
            expected_generation_id=stored.pipeline_generation_id,
        )
        await session.commit()

    assert document.status == DocumentStatus.statement_failed
    assert document.statement_extraction_config_reference_json is None
    async with session_factory() as session:
        assert (
            await session.get(
                DocumentTexSourceCheckpoint,
                {
                    "document_id": document_id,
                    "pipeline_generation_id": document.pipeline_generation_id,
                },
            )
            is None
        )


async def test_concurrent_explicit_rag_retries_create_distinct_tokens(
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
                    "system_number": "1",
                    "statement": "Theorem 1.",
                }
            ]
        }
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        admission = await RAGWorkRepository(session).admit_prepared_handoff(
            document_id,
            expected_generation_id=document.pipeline_generation_id,
        )
        assert admission is not None
        await session.commit()

    ready = 0
    ready_lock = asyncio.Lock()
    release = asyncio.Event()

    async def retry():
        nonlocal ready
        async with session_factory() as session:
            async with ready_lock:
                ready += 1
                if ready == 2:
                    release.set()
            await release.wait()
            result = await _ingest(session, session_factory).mark_rag_pending_for_retry(
                document_id
            )
            await session.commit()
            return result

    results = await asyncio.gather(retry(), retry())

    assert [result.outcome.value for result in results] == ["resumed", "resumed"]
    assert results[0].run_token != results[1].run_token
    async with session_factory() as session:
        stored = await session.get(Document, document_id)
    assert stored is not None
    assert stored.status == DocumentStatus.chunks_pending
