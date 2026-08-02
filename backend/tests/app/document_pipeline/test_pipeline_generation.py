from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select

from app.document_pipeline.state import (
    DocumentPipelineGenerationStaleError,
    DocumentPipelineStateService,
    begin_fresh_pipeline_generation,
    indexing_progress,
)
from app.document_pipeline.tasks import _resolve_worker_generation
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentStatementExtractionPart,
)
from app.documents.pdf_uploads import ValidatedSourcePdf
from app.ingestion.ingest import DocumentIngestService
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from tests.app.factories import default_ocr_source_pdf


async def test_validated_upload_creates_one_durable_pipeline_generation(
    session_factory,
    app_factory,
) -> None:
    project_id = await app_factory.create_project()
    source_pdf = ValidatedSourcePdf.from_bytes(
        default_ocr_source_pdf(),
        filename="generation.pdf",
        title="Generation",
        max_size_bytes=10_000_000,
    )

    async with session_factory() as session:
        document = await DocumentIngestService(
            session
        ).create_validated_document_record(
            project_id=project_id,
            source_pdf=source_pdf,
            ocr_auto_process_on_upload=False,
        )
        generation_id = document.pipeline_generation_id
        await session.commit()

    assert isinstance(generation_id, UUID)
    async with session_factory() as session:
        stored = await session.get(Document, document.id)
    assert stored is not None
    assert stored.pipeline_generation_id == generation_id
    assert stored.accepts_legacy_pipeline_tasks is False


async def test_stale_generation_cannot_write_status_or_progress(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.ocr_pending)
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        stale_generation_id = document.pipeline_generation_id
        current_generation_id = await begin_fresh_pipeline_generation(
            session, document_id
        )
        await session.commit()

    assert current_generation_id != stale_generation_id
    async with session_factory() as session:
        state = DocumentPipelineStateService(session)
        with pytest.raises(DocumentPipelineGenerationStaleError):
            await state.update_status(
                document_id,
                DocumentStatus.failed,
                expected_pipeline_generation_id=stale_generation_id,
            )
        with pytest.raises(DocumentPipelineGenerationStaleError):
            await state.update_processing_progress(
                document_id=document_id,
                expected_pipeline_generation_id=stale_generation_id,
                progress=indexing_progress(completed=1, total=2),
            )
        await session.rollback()

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
    assert stored is not None
    assert stored.pipeline_generation_id == current_generation_id
    assert stored.status == DocumentStatus.uploaded
    assert stored.processing_progress_json is None


async def test_generation_fence_refreshes_a_preloaded_identity_map(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.ocr_pending)

    async with session_factory() as stale_session:
        preloaded = await stale_session.get(Document, document_id)
        assert preloaded is not None
        stale_generation_id = preloaded.pipeline_generation_id
        await stale_session.commit()

        async with session_factory() as rebuild_session:
            current_generation_id = await begin_fresh_pipeline_generation(
                rebuild_session,
                document_id,
            )
            await rebuild_session.commit()

        with pytest.raises(DocumentPipelineGenerationStaleError):
            await DocumentPipelineStateService(stale_session).update_status(
                document_id,
                DocumentStatus.failed,
                expected_pipeline_generation_id=stale_generation_id,
            )
        await stale_session.rollback()

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
    assert stored is not None
    assert stored.pipeline_generation_id == current_generation_id
    assert stored.status == DocumentStatus.uploaded


async def test_only_backfilled_generation_accepts_headerless_worker_delivery(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.ocr_pending)
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        generation_id = document.pipeline_generation_id
        assert (
            await _resolve_worker_generation(
                session_factory,
                document_id=document_id,
                expected_pipeline_generation_id=None,
            )
            is None
        )
        document.accepts_legacy_pipeline_tasks = True
        await session.commit()

    assert (
        await _resolve_worker_generation(
            session_factory,
            document_id=document_id,
            expected_pipeline_generation_id=None,
        )
        == generation_id
    )

    async with session_factory() as session:
        new_generation_id = await begin_fresh_pipeline_generation(session, document_id)
        await session.commit()

    assert new_generation_id != generation_id
    assert (
        await _resolve_worker_generation(
            session_factory,
            document_id=document_id,
            expected_pipeline_generation_id=None,
        )
        is None
    )


async def test_fresh_generation_atomically_clears_pipeline_owned_graph(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        rag_manifest_json={"chunk_count": 1}
    )
    await app_factory.add_artifact(
        document_id,
        annotated_pdf=b"%PDF-1.4 user display copy",
    )
    await app_factory.request_extraction_config_record(document_id=document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        old_generation_id = document.pipeline_generation_id
        source_pdf = artifact.source_pdf
        source_pdf_sha256 = artifact.source_pdf_sha256
        annotated_pdf = artifact.annotated_pdf
        annotation_revision = artifact.annotation_revision

        document.status = DocumentStatus.indexing_failed
        document.processing_progress_json = indexing_progress(
            completed=1, total=2
        ).model_dump(mode="json")
        document.rag_indexing_state = RAGIndexingState.interrupted
        document.rag_indexing_run_token = uuid4()
        document.rag_indexing_owner_task_id = "old-owner"
        document.rag_indexing_celery_task_id = "old-task"
        document.rag_indexing_dispatch_token = uuid4()
        document.rag_indexing_request_id = "old-request"
        document.rag_indexing_source_ocr_markdown_sha256 = "a" * 64
        document.rag_indexing_source_ocr_blocks_sha256 = "b" * 64
        document.rag_indexing_source_pdf_sha256 = "c" * 64
        document.rag_indexing_plan_sha256 = "d" * 64
        document.rag_indexing_lease_expires_at = datetime.now(UTC) + timedelta(
            minutes=5
        )
        session.add_all(
            [
                DocumentAlignmentPage(
                    document_id=document_id,
                    page_index=0,
                    alignment_version=1,
                    alignment_json={"page_index": 0},
                ),
                DocumentStatementExtractionPart(
                    document_id=document_id,
                    run_key="run",
                    chunk_id="part",
                    source_start=0,
                    source_end=1,
                    source_text_sha256="e" * 64,
                    payload_json={},
                ),
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="chunk",
                    text="chunk",
                    search_text="chunk",
                    embedding=[0.1, 0.2],
                ),
            ]
        )
        statement = DocumentStatement(
            document_id=document_id,
            statement_index=0,
            statement_type="theorem",
            system_number="1",
            statement_text="Statement",
            statement_text_origin="llm",
        )
        session.add(statement)
        await session.flush()
        session.add(
            DocumentStatementLabel(
                document_statement_id=statement.id,
                document_id=document_id,
                label_kind="system_number",
                normalized_type="theorem",
                normalized_label="1",
            )
        )
        await session.commit()

    async with session_factory() as session:
        new_generation_id = await begin_fresh_pipeline_generation(session, document_id)
        await session.commit()

    assert new_generation_id != old_generation_id
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.uploaded
        assert document.accepts_legacy_pipeline_tasks is False
        assert document.processing_progress_json is None
        assert document.rag_indexing_state is None
        assert document.rag_indexing_run_token is None
        assert document.rag_indexing_owner_task_id is None
        assert document.rag_indexing_celery_task_id is None
        assert document.rag_indexing_dispatch_token is None
        assert document.rag_indexing_request_id is None
        assert document.rag_indexing_source_ocr_markdown_sha256 is None
        assert document.rag_indexing_source_ocr_blocks_sha256 is None
        assert document.rag_indexing_source_pdf_sha256 is None
        assert document.rag_indexing_plan_sha256 is None
        assert document.rag_indexing_lease_expires_at is None
        assert artifact.source_pdf == source_pdf
        assert artifact.source_pdf_sha256 == source_pdf_sha256
        assert artifact.annotated_pdf == annotated_pdf
        assert artifact.annotation_revision == annotation_revision
        assert artifact.ocr_markdown is None
        assert artifact.ocr_markdown_sha256 is None
        assert artifact.ocr_blocks_json is None
        assert artifact.ocr_blocks_sha256 is None
        assert artifact.pdf_line_index_json is None
        assert artifact.pdf_line_index_version is None
        assert artifact.pdf_line_index_source_pdf_sha256 is None
        assert artifact.rag_manifest_json is None
        for model in (
            DocumentAlignmentPage,
            DocumentStatementExtractionPart,
            DocumentStatementLabel,
            DocumentStatement,
            DocumentChunk,
            ExtractionPipelineConfigRecord,
        ):
            assert (
                await session.scalar(
                    select(func.count())
                    .select_from(model)
                    .where(model.document_id == document_id)
                )
                == 0
            )
