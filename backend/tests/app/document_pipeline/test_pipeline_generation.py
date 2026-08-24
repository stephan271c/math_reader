from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select

from app.document_pipeline.state import (
    DocumentPipelineGenerationStaleError,
    DocumentPipelineStateService,
    begin_fresh_pipeline_generation,
    embedding_progress,
)
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentStatementExtractionCheckpoint,
)
from app.documents.pdf_uploads import ValidatedSourcePdf
from app.ingestion.ingest import DocumentIngestService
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
                expected_generation_id=stale_generation_id,
            )
        with pytest.raises(DocumentPipelineGenerationStaleError):
            await state.update_processing_progress(
                document_id=document_id,
                expected_generation_id=stale_generation_id,
                progress=embedding_progress(completed=1, total=2),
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
                expected_generation_id=stale_generation_id,
            )
        await stale_session.rollback()

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
    assert stored is not None
    assert stored.pipeline_generation_id == current_generation_id
    assert stored.status == DocumentStatus.uploaded


async def test_fresh_generation_atomically_clears_pipeline_owned_graph(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    await app_factory.add_artifact(
        document_id,
        annotations_json={
            "version": 1,
            "annotations": [],
            "deleted_annotation_ids": ["source-note"],
        },
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        old_generation_id = document.pipeline_generation_id
        source_pdf = artifact.source_pdf
        annotations_json = artifact.annotations_json
        annotation_revision = artifact.annotation_revision

        document.status = DocumentStatus.indexing_failed
        document.processing_progress_json = embedding_progress(
            completed=1, total=2
        ).model_dump(mode="json")
        document.rag_indexing_state = RAGIndexingState.interrupted
        document.rag_indexing_run_token = uuid4()
        document.rag_embedding_plan_key = "d" * 64
        session.add_all(
            [
                DocumentAlignmentPage(
                    document_id=document_id,
                    page_index=0,
                    alignment_version=1,
                    pipeline_generation_id=old_generation_id,
                    ocr_revision=artifact.ocr_revision,
                    alignment_json={"page_index": 0},
                ),
                DocumentStatementExtractionCheckpoint(
                    document_id=document_id,
                    pipeline_generation_id=old_generation_id,
                    chunk_id="part",
                    input_fingerprint="f" * 64,
                    normalized_result_json={"response": []},
                    expires_at=datetime.now(UTC) + timedelta(hours=1),
                ),
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="chunk",
                    text="chunk",
                    search_text="chunk",
                    markdown_start_offset=0,
                    markdown_end_offset=1,
                    statement_part_memberships_json=[],
                    embedding=[0.1, 0.2, *([0.0] * 1022)],
                ),
            ]
        )
        statement = DocumentStatement(
            document_id=document_id,
            statement_index=0,
            statement_type="theorem",
            system_number="1",
            statement_text="Statement",
            markdown_start_offset=0,
            markdown_end_offset=1,
        )
        session.add(statement)
        await session.flush()
        session.add(
            DocumentStatementLabel(
                document_statement_id=statement.id,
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
        assert document.processing_progress_json is None
        assert document.rag_indexing_state is None
        assert document.rag_indexing_run_token is None
        assert document.rag_embedding_plan_key is None
        assert artifact.source_pdf == source_pdf
        assert artifact.annotations_json == annotations_json
        assert artifact.annotation_revision == annotation_revision
        assert artifact.ocr_markdown is None
        assert artifact.ocr_blocks_json is None
        assert artifact.pdf_line_index_json is None
        assert artifact.pdf_line_index_version is None
        for model in (
            DocumentAlignmentPage,
            DocumentStatementExtractionCheckpoint,
            DocumentStatement,
            DocumentChunk,
        ):
            assert (
                await session.scalar(
                    select(func.count())
                    .select_from(model)
                    .where(model.document_id == document_id)
                )
                == 0
            )
        assert (
            await session.scalar(
                select(func.count()).select_from(DocumentStatementLabel)
            )
            == 0
        )
