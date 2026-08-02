from __future__ import annotations

import asyncio
from contextlib import suppress
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event as sqlalchemy_event
from sqlalchemy import null, select, update
from sqlalchemy.exc import IntegrityError

from app.core.config import get_settings
from app.documents.enums import DocumentStatus
from app.documents.exceptions import (
    DocumentNotFoundError,
    DocumentOcrNotReadyError,
    DocumentOcrRetryNotAllowedError,
    DocumentPdfNotFoundError,
    DocumentStatementExtractionNotResumableError,
)
from app.documents.models import Document, DocumentArtifact
from app.documents.pdf_uploads import ValidatedSourcePdf
from app.ingestion.ingest import DocumentIngestService
from app.projects.models import Project, ProjectDocument
from app.projects.repository import ProjectsRepository
from app.rag.ownership import RAGLeasePolicy
from doc_processing.layout.artifacts.pdf_line_index import PDF_LINE_INDEX_VERSION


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
                pdf_line_index_source_pdf_sha256=null(),
            )
        )
        await session.commit()


async def test_link_existing_documents_stages_only_missing_distinct_memberships(
    session_factory,
    app_factory,
) -> None:
    project_id, linked_document_id = await app_factory.create_project_with_document()
    new_document_id = await app_factory.create_document(
        title="New Link",
        original_filename="new-link.pdf",
        status=DocumentStatus.uploaded,
    )

    async with session_factory() as session:
        documents = await _ingest(session, session_factory).link_existing_documents(
            project_id=project_id,
            document_ids=[
                linked_document_id,
                new_document_id,
                new_document_id,
                linked_document_id,
            ],
        )
        await session.commit()

    assert {document.id for document in documents} == {
        linked_document_id,
        new_document_id,
    }
    async with session_factory() as session:
        links = list(
            await session.scalars(
                select(ProjectDocument).where(ProjectDocument.project_id == project_id)
            )
        )
    assert {link.document_id for link in links} == {
        linked_document_id,
        new_document_id,
    }


async def test_link_existing_documents_does_not_commit_caller_session(
    session_factory,
) -> None:
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        document = Document(
            title="Uncommitted Link",
            original_filename="uncommitted.pdf",
            file_size=8,
            checksum_sha256="9" * 64,
            status=DocumentStatus.uploaded,
        )
        session.add_all([project, document])
        await session.commit()
        project_id = project.id
        document_id = document.id

    async with session_factory() as session:
        await _ingest(session, session_factory).link_existing_documents(
            project_id=project_id,
            document_ids=[document_id],
        )
        await session.rollback()

    async with session_factory() as session:
        link = await session.get(
            ProjectDocument,
            {"project_id": project_id, "document_id": document_id},
        )

    assert link is None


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
            assert (
                artifact.pdf_line_index_source_pdf_sha256 == artifact.source_pdf_sha256
            )
        elif line_index_state == "absent":
            assert artifact.pdf_line_index_json is None
            assert artifact.pdf_line_index_version is None
            assert artifact.pdf_line_index_source_pdf_sha256 is None
        else:
            assert artifact.pdf_line_index_json is not None
            assert artifact.pdf_line_index_version is None
            assert artifact.pdf_line_index_source_pdf_sha256 is not None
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
async def test_mark_ocr_pending_for_retry_repairs_legacy_settled_document(
    session_factory,
    app_factory,
    status: DocumentStatus,
) -> None:
    document_id = await app_factory.create_document(status=status)
    await app_factory.add_artifact(document_id, source_pdf=b"%PDF legacy retry")
    await _store_migration_shaped_absent_line_index(session_factory, document_id)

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
        DocumentStatus.uploaded,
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


async def test_concurrent_ocr_retry_admits_exactly_one_enqueue(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.indexed)
    await app_factory.add_artifact(document_id, source_pdf=b"%PDF legacy retry")
    await _store_migration_shaped_absent_line_index(session_factory, document_id)

    async with (
        session_factory() as winning_session,
        session_factory() as losing_session,
    ):
        winner = await _ingest(
            winning_session, session_factory
        ).mark_ocr_pending_for_retry(document_id)
        assert winner.should_enqueue is True
        assert winning_session.in_transaction() is True

        losing_update_reached = asyncio.Event()
        losing_update_completed = asyncio.Event()
        losing_connection = await losing_session.connection()

        def is_contested_document_update(context) -> bool:
            return bool(
                context.isupdate
                and context.compiled is not None
                and context.compiled.statement.table.name == Document.__tablename__
            )

        def observe_contested_document_update_start(
            _connection,
            _cursor,
            _statement,
            _parameters,
            context,
            _executemany,
        ) -> None:
            if is_contested_document_update(context):
                losing_update_reached.set()

        def observe_contested_document_update_completion(
            _connection,
            _cursor,
            _statement,
            _parameters,
            context,
            _executemany,
        ) -> None:
            if is_contested_document_update(context):
                losing_update_completed.set()

        sqlalchemy_event.listen(
            losing_connection.sync_connection,
            "before_cursor_execute",
            observe_contested_document_update_start,
        )
        sqlalchemy_event.listen(
            losing_connection.sync_connection,
            "after_cursor_execute",
            observe_contested_document_update_completion,
        )
        loser_task = asyncio.create_task(
            _ingest(losing_session, session_factory).mark_ocr_pending_for_retry(
                document_id
            )
        )
        try:
            await asyncio.wait_for(losing_update_reached.wait(), timeout=5)
            assert loser_task.done() is False
            assert losing_update_completed.is_set() is False
            await winning_session.commit()
            loser = await asyncio.wait_for(loser_task, timeout=5)
            assert losing_update_completed.is_set() is True
            await losing_session.commit()
        finally:
            sqlalchemy_event.remove(
                losing_connection.sync_connection,
                "before_cursor_execute",
                observe_contested_document_update_start,
            )
            sqlalchemy_event.remove(
                losing_connection.sync_connection,
                "after_cursor_execute",
                observe_contested_document_update_completion,
            )
            if not loser_task.done():
                loser_task.cancel()
                with suppress(asyncio.CancelledError):
                    await loser_task

    results = [winner, loser]

    assert sum(result.should_enqueue for result in results) == 1
    assert loser.should_enqueue is False
    assert all(
        result.document.status == DocumentStatus.ocr_pending for result in results
    )


async def test_record_ocr_enqueue_failure_marks_document_failed(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.ocr_pending)

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
        assert stored is not None
        document = await _ingest(session, session_factory).record_ocr_enqueue_failure(
            document_id,
            expected_pipeline_generation_id=stored.pipeline_generation_id,
        )
        await session.commit()

    assert document.status == DocumentStatus.failed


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
        preparation = await _ingest(
            session, session_factory
        ).mark_statement_extraction_pending_for_resume(document_id)
        await session.commit()

    assert preparation.should_enqueue is True
    assert preparation.document.status == DocumentStatus.statements_pending


@pytest.mark.parametrize(
    "metadata_state",
    ["absent", "partial", "stale_version", "digest_mismatch"],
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
            artifact.pdf_line_index_source_pdf_sha256 = None
        elif metadata_state == "partial":
            artifact.pdf_line_index_version = None
        elif metadata_state == "stale_version":
            assert artifact.pdf_line_index_version is not None
            artifact.pdf_line_index_version += 1
        else:
            artifact.pdf_line_index_source_pdf_sha256 = "f" * 64
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(DocumentOcrNotReadyError):
            await _ingest(
                session, session_factory
            ).mark_statement_extraction_pending_for_resume(document_id)
        stored = await session.get(Document, document_id)

    assert stored is not None
    assert stored.status == DocumentStatus.statement_failed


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
        preparation = await _ingest(
            session, session_factory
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
        stored = await session.get(Document, document_id)
        assert stored is not None
        document = await _ingest(
            session, session_factory
        ).record_statement_extraction_enqueue_failure(
            document_id,
            expected_pipeline_generation_id=stored.pipeline_generation_id,
        )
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
                    "system_number": "1",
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

    async def retry():
        nonlocal ready
        async with session_factory() as session:
            async with ready_lock:
                ready += 1
                if ready == 2:
                    release.set()
            await release.wait()
            result = await _ingest(session, session_factory).mark_rag_pending_for_retry(
                document_id,
                lease_policy=RAGLeasePolicy.from_settings(get_settings()),
            )
            await session.commit()
            return result

    results = await asyncio.gather(retry(), retry(), return_exceptions=True)

    assert all(not isinstance(result, Exception) for result in results)
    assert sorted(result.outcome.value for result in results) == ["joined", "resumed"]
    async with session_factory() as session:
        stored = await session.get(Document, document_id)
    assert stored is not None
    assert stored.status == DocumentStatus.chunks_pending
