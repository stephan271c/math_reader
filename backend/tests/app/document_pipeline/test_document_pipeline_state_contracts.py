from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

import app.document_pipeline.state as pipeline_state
from app.document_pipeline.state import (
    DocumentPipelineStateInvariantError,
    DocumentPipelineStateService,
    embedding_progress,
    statement_extraction_progress,
)
from app.documents.enums import DocumentStatus
from app.documents.models import (
    Document,
    DocumentStatementExtractionCheckpoint,
    DocumentTexSourceCheckpoint,
)


def test_statement_extraction_progress_rejects_negative_completed() -> None:
    with pytest.raises(ValidationError):
        statement_extraction_progress(completed=-1, total=3)


def test_statement_extraction_progress_rejects_negative_total() -> None:
    with pytest.raises(ValidationError):
        statement_extraction_progress(completed=1, total=-3)


def test_statement_extraction_progress_allows_unknown_total() -> None:
    progress = statement_extraction_progress(completed=0, total=None)

    assert progress.model_dump(mode="json") == {
        "phase": "statement_extraction",
        "completed": 0,
        "total": None,
    }


def test_statement_extraction_progress_preserves_valid_counters() -> None:
    progress = statement_extraction_progress(
        completed=2,
        total=3,
    )

    assert progress.model_dump(mode="json") == {
        "phase": "statement_extraction",
        "completed": 2,
        "total": 3,
    }


def test_embedding_progress_uses_chunk_counters() -> None:
    progress = embedding_progress(completed=100, total=2_000)

    assert progress.model_dump(mode="json") == {
        "phase": "embedding",
        "completed": 100,
        "total": 2_000,
    }


async def test_mark_statement_pending_if_resumable_rowcount_zero_returns_none_without_reload(
    monkeypatch,
) -> None:
    document_id = uuid4()

    class _Session:
        async def execute(self, statement):
            return object()

        async def get(self, model, key):
            raise AssertionError("rowcount-zero transition should not reload")

    monkeypatch.setattr(pipeline_state, "dml_rowcount", lambda result: 0)

    result = await DocumentPipelineStateService(
        _Session()  # type: ignore[arg-type]
    ).mark_statement_extraction_pending_if_resumable(document_id)

    assert result is None


async def test_mark_statement_pending_if_resumable_nonzero_missing_reload_raises(
    monkeypatch,
) -> None:
    document_id = uuid4()

    class _Session:
        async def execute(self, statement):
            return object()

        async def get(self, model, key):
            assert model is Document
            assert key == document_id
            return None

        async def refresh(self, document):
            raise AssertionError("missing reload should fail before refresh")

    monkeypatch.setattr(pipeline_state, "dml_rowcount", lambda result: 1)

    with pytest.raises(DocumentPipelineStateInvariantError, match=str(document_id)):
        await DocumentPipelineStateService(
            _Session()  # type: ignore[arg-type]
        ).mark_statement_extraction_pending_if_resumable(document_id)


@pytest.mark.parametrize(
    "initial_status",
    [DocumentStatus.ocr_ready, DocumentStatus.statement_failed],
)
async def test_mark_statement_pending_if_resumable_updates_document(
    session_factory,
    app_factory,
    initial_status: DocumentStatus,
) -> None:
    document_id: UUID = await app_factory.create_document(status=initial_status)

    async with session_factory() as session:
        document = await DocumentPipelineStateService(
            session
        ).mark_statement_extraction_pending_if_resumable(document_id)
        await session.commit()

    assert document is not None
    assert document.status == DocumentStatus.statements_pending
    assert document.processing_progress_json is None

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
    assert stored is not None
    assert stored.status == DocumentStatus.statements_pending
    assert stored.processing_progress_json is None


async def test_statement_task_lease_rejects_competing_live_task_and_allows_expired_takeover(
    session_factory,
    app_factory,
) -> None:
    document_id: UUID = await app_factory.create_document(
        status=DocumentStatus.ocr_ready
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        generation_id = document.pipeline_generation_id
        state = DocumentPipelineStateService(session)
        assert await state.claim_statement_extraction_task(
            document_id=document_id,
            expected_generation_id=generation_id,
            celery_task_id="task-a",
            lease_seconds=90,
        )
        await session.commit()

    async with session_factory() as session:
        state = DocumentPipelineStateService(session)
        assert not await state.claim_statement_extraction_task(
            document_id=document_id,
            expected_generation_id=generation_id,
            celery_task_id="task-b",
            lease_seconds=90,
        )
        await session.rollback()
        document = await session.get(Document, document_id)
        assert document is not None
        document.statement_extraction_lease_expires_at = datetime.now(UTC) - timedelta(
            seconds=1
        )
        await session.commit()

    async with session_factory() as session:
        state = DocumentPipelineStateService(session)
        assert await state.claim_statement_extraction_task(
            document_id=document_id,
            expected_generation_id=generation_id,
            celery_task_id="task-b",
            lease_seconds=90,
        )
        await session.commit()
        stored = await session.get(Document, document_id)
        assert stored is not None
        assert stored.statement_extraction_task_id == "task-b"
        assert stored.statement_extraction_active


async def test_statement_lease_claim_and_heartbeat_renew_checkpoint_expiry(
    session_factory,
    app_factory,
) -> None:
    document_id: UUID = await app_factory.create_document(
        status=DocumentStatus.ocr_ready
    )
    expired_at = datetime.now(UTC) - timedelta(hours=1)
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        generation_id = document.pipeline_generation_id
        session.add_all(
            [
                DocumentStatementExtractionCheckpoint(
                    document_id=document_id,
                    pipeline_generation_id=generation_id,
                    chunk_id="chunk_001",
                    input_fingerprint="a" * 64,
                    normalized_result_json={"response": []},
                    expires_at=expired_at,
                ),
                DocumentTexSourceCheckpoint(
                    document_id=document_id,
                    pipeline_generation_id=generation_id,
                    input_fingerprint="b" * 64,
                    source_archive=b"source",
                    source_magic_type="tex",
                    expires_at=expired_at,
                ),
            ]
        )
        await session.commit()

    retention = timedelta(hours=1)
    async with session_factory() as session:
        state = DocumentPipelineStateService(session)
        assert await state.claim_statement_extraction_task(
            document_id=document_id,
            expected_generation_id=generation_id,
            celery_task_id="task-a",
            lease_seconds=90,
            checkpoint_retention=retention,
        )
        await session.commit()
        statement_checkpoint = await session.get(
            DocumentStatementExtractionCheckpoint,
            {
                "document_id": document_id,
                "pipeline_generation_id": generation_id,
                "chunk_id": "chunk_001",
            },
        )
        tex_checkpoint = await session.get(
            DocumentTexSourceCheckpoint,
            {
                "document_id": document_id,
                "pipeline_generation_id": generation_id,
            },
        )
        assert statement_checkpoint is not None
        assert tex_checkpoint is not None
        claimed_expiry = statement_checkpoint.expires_at
        assert claimed_expiry == tex_checkpoint.expires_at

    async with session_factory() as session:
        assert await DocumentPipelineStateService(
            session
        ).renew_statement_extraction_task(
            document_id=document_id,
            expected_generation_id=generation_id,
            celery_task_id="task-a",
            lease_seconds=90,
            checkpoint_retention=retention + timedelta(minutes=1),
        )
        await session.commit()
        statement_checkpoint = await session.get(
            DocumentStatementExtractionCheckpoint,
            {
                "document_id": document_id,
                "pipeline_generation_id": generation_id,
                "chunk_id": "chunk_001",
            },
        )
        assert statement_checkpoint is not None
        assert statement_checkpoint.expires_at > claimed_expiry


async def test_indexing_failure_preserves_last_progress(
    session_factory,
    app_factory,
) -> None:
    document_id: UUID = await app_factory.create_document(
        status=DocumentStatus.indexing_pending
    )
    progress = embedding_progress(completed=100, total=2_000)

    async with session_factory() as session:
        state = DocumentPipelineStateService(session)
        document = await session.get(Document, document_id)
        assert document is not None
        await state.update_processing_progress(
            document_id=document_id,
            expected_generation_id=document.pipeline_generation_id,
            progress=progress,
        )
        await state.update_status(
            document_id,
            DocumentStatus.indexing_failed,
            expected_generation_id=document.pipeline_generation_id,
        )
        await session.commit()

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
    assert stored is not None
    assert stored.status == DocumentStatus.indexing_failed
    assert stored.processing_progress_json == progress.model_dump(mode="json")


async def test_resumed_indexing_start_preserves_last_progress(
    session_factory,
    app_factory,
) -> None:
    document_id: UUID = await app_factory.create_document(
        status=DocumentStatus.chunks_pending
    )
    progress = embedding_progress(completed=100, total=2_000)

    async with session_factory() as session:
        state = DocumentPipelineStateService(session)
        document = await session.get(Document, document_id)
        assert document is not None
        await state.update_processing_progress(
            document_id=document_id,
            expected_generation_id=document.pipeline_generation_id,
            progress=progress,
        )
        await state.update_status(
            document_id,
            DocumentStatus.indexing_pending,
            expected_generation_id=document.pipeline_generation_id,
        )
        await session.commit()

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
    assert stored is not None
    assert stored.status == DocumentStatus.indexing_pending
    assert stored.processing_progress_json == progress.model_dump(mode="json")
