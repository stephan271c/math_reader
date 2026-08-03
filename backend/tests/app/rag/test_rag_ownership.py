from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from app.core.config import get_settings
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import RagChunkDraft, RagIndexingResult
from app.rag.models import DocumentChunk
from app.rag.ownership import (
    RAGAdmissionOutcome,
    RAGExecutionFence,
    RAGLeasePolicy,
    RAGOwnershipLostError,
    RAGWorkRepository,
    rag_embedding_plan_key,
)
from app.rag.repository import RAGCheckpointRepository
from doc_processing.retrieval.contracts import (
    RAGChunkingConfig,
    RagChunkerSnapshot,
    RagStatementSpanMatchCounts,
    RagStatementSpanValidationSnapshot,
)
from tests.app.factories import AppTestFactory


def _policy() -> RAGLeasePolicy:
    return RAGLeasePolicy.from_settings(get_settings())


def _result(document_id, *, chunk_count: int = 2) -> RagIndexingResult:
    return RagIndexingResult(
        document_id=document_id,
        ocr_revision=1,
        chunker=RagChunkerSnapshot(
            version="test",
            config=RAGChunkingConfig(max_chars=120, min_chunk_chars=0),
        ),
        statement_span_validation=RagStatementSpanValidationSnapshot(
            match_kind_counts=RagStatementSpanMatchCounts(
                exact=0,
                compact_whitespace=0,
                fuzzy=0,
                partial=0,
                mismatch=0,
                invalid_offsets=0,
            ),
            skipped_examples=(),
        ),
        chunks=tuple(
            RagChunkDraft(
                chunk_id=f"chunk_{index}",
                text=f"Chunk {index}",
                search_text=f"chunk {index}",
                pdf_regions=(),
                line_regions=(),
            )
            for index in range(chunk_count)
        ),
    )


async def _admit_ready(app_factory: AppTestFactory, session_factory, pdf_bytes: bytes):
    _, document_id = await app_factory.create_project_with_ocr_document(
        source_pdf=pdf_bytes
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.indexing_failed
        admission = await RAGWorkRepository(session, _policy()).admit(document_id)
        assert admission is not None
        await session.commit()
    return document_id, admission


def _fence(admission) -> RAGExecutionFence:
    return RAGExecutionFence(
        document_id=admission.document.id,
        pipeline_generation_id=admission.pipeline_generation_id,
        run_token=admission.run_token,
    )


def test_embedding_plan_key_covers_embedding_contract() -> None:
    from uuid import uuid4

    result = _result(uuid4())
    baseline = rag_embedding_plan_key(
        result,
        model_name="model-a",
        backend="torch",
        dimensions=2,
    )

    assert baseline != rag_embedding_plan_key(
        result,
        model_name="model-b",
        backend="torch",
        dimensions=2,
    )
    assert baseline != rag_embedding_plan_key(
        result,
        model_name="model-a",
        backend="onnx",
        dimensions=2,
    )
    assert baseline != rag_embedding_plan_key(
        result,
        model_name="model-a",
        backend="torch",
        dimensions=3,
    )
    assert baseline != rag_embedding_plan_key(
        result.model_copy(update={"ocr_revision": 2}),
        model_name="model-a",
        backend="torch",
        dimensions=2,
    )


async def test_live_admission_joins_and_expired_admission_resumes(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id, first = await _admit_ready(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        joined = await RAGWorkRepository(session, _policy()).admit(document_id)
        assert joined is not None
        assert joined.outcome == RAGAdmissionOutcome.joined
        assert not joined.should_dispatch
        assert joined.run_token == first.run_token

        document = joined.document
        document.rag_indexing_lease_expires_at = datetime.now(UTC) - timedelta(
            seconds=1
        )
        document.rag_embedding_plan_key = "a" * 64
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="checkpoint",
                text="Checkpoint",
                search_text="checkpoint",
                embedding=[1.0, 0.0],
            )
        )
        await session.commit()

    async with session_factory() as session:
        resumed = await RAGWorkRepository(session, _policy()).admit(document_id)
        assert resumed is not None
        assert resumed.outcome == RAGAdmissionOutcome.resumed
        assert resumed.should_dispatch
        assert resumed.run_token != first.run_token
        assert resumed.document.rag_embedding_plan_key == "a" * 64
        assert (
            await session.scalar(
                select(DocumentChunk.id).where(DocumentChunk.document_id == document_id)
            )
            is not None
        )


async def test_complete_legacy_revision_zero_artifact_is_rag_ready(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    _, document_id = await app_factory.create_project_with_ocr_document(
        source_pdf=pdf_bytes
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        document.status = DocumentStatus.indexing_failed
        artifact.ocr_revision = 0
        admission = await RAGWorkRepository(session, _policy()).admit(document_id)

    assert admission is not None
    assert admission.outcome == RAGAdmissionOutcome.admitted


async def test_claim_preserves_fixed_deadline_for_broker_redelivery(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id, admission = await _admit_ready(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        repository = RAGWorkRepository(session, _policy())
        document = await session.get(Document, document_id)
        assert document is not None
        admitted_deadline = document.rag_indexing_lease_expires_at
        first_deadline = await repository.claim(
            document_id, run_token=admission.run_token
        )
        assert first_deadline is not None
        assert first_deadline == admitted_deadline
        await session.commit()
    async with session_factory() as session:
        repository = RAGWorkRepository(session, _policy())
        assert not await repository.claim(document_id, run_token=admission.run_token)
        redelivered_deadline = await repository.claim(
            document_id,
            run_token=admission.run_token,
            redelivered=True,
        )
        assert redelivered_deadline is not None
        document = await session.get(Document, document_id)
        assert document is not None
        assert redelivered_deadline == document.rag_indexing_lease_expires_at
        assert redelivered_deadline == first_deadline


@pytest.mark.parametrize("mode", ["queued", "active", "indexing_pending"])
async def test_force_reindex_replaces_live_or_pending_run_and_clears_checkpoint(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    mode: str,
) -> None:
    document_id, first = await _admit_ready(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        repository = RAGWorkRepository(session, _policy())
        if mode == "active":
            assert await repository.claim(document_id, run_token=first.run_token)
        document = await session.get(Document, document_id)
        assert document is not None
        if mode == "indexing_pending":
            document.status = DocumentStatus.indexing_pending
            document.rag_indexing_state = RAGIndexingState.interrupted
        document.processing_progress_json = {
            "phase": "embedding",
            "completed": 1,
            "total": 2,
            "unit": "chunks",
            "message": None,
        }
        document.rag_embedding_plan_key = "a" * 64
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="old-checkpoint",
                text="Old checkpoint",
                search_text="old checkpoint",
                embedding=[1.0, 0.0],
            )
        )
        await session.commit()

    async with session_factory() as session:
        replacement = await RAGWorkRepository(session, _policy()).admit(
            document_id,
            force_reindex=True,
        )
        assert replacement is not None
        assert replacement.outcome == RAGAdmissionOutcome.replaced
        assert replacement.run_token != first.run_token
        assert replacement.document.status == DocumentStatus.chunks_pending
        assert replacement.document.rag_indexing_state == RAGIndexingState.queued
        assert replacement.document.rag_embedding_plan_key is None
        assert replacement.document.processing_progress_json is None
        assert (
            await session.scalar(
                select(DocumentChunk.id).where(DocumentChunk.document_id == document_id)
            )
            is None
        )


async def test_replaced_run_token_cannot_mutate_new_run(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id, first = await _admit_ready(app_factory, session_factory, pdf_bytes)
    old_fence = _fence(first)
    async with session_factory() as session:
        repository = RAGWorkRepository(session, _policy())
        assert await repository.claim(document_id, run_token=first.run_token)
        replacement = await repository.admit(document_id, force_reindex=True)
        assert replacement is not None
        assert replacement.outcome == RAGAdmissionOutcome.replaced
        await session.commit()

    new_fence = _fence(replacement)
    result = _result(document_id, chunk_count=1)
    async with session_factory() as session:
        repository = RAGWorkRepository(session, _policy())
        assert await repository.claim(document_id, run_token=replacement.run_token)
        await repository.claim_embedding_plan(fence=new_fence, plan_key="b" * 64)
        await RAGCheckpointRepository(session).load_or_create_chunk_embeddings(
            result=result,
            fence=new_fence,
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(RAGOwnershipLostError):
            await RAGCheckpointRepository(session).store_chunk_embeddings(
                embeddings={"chunk_0": [1.0, 0.0]},
                fence=old_fence,
                completed=1,
                total=1,
                expected_dimensions=2,
            )
        await session.rollback()
    async with session_factory() as session:
        repository = RAGWorkRepository(session)
        with pytest.raises(RAGOwnershipLostError):
            await repository.store_progress(fence=old_fence, completed=1, total=1)
        with pytest.raises(RAGOwnershipLostError):
            await repository.complete(fence=old_fence)
        assert not await repository.fail_if_owned(fence=old_fence)
    async with session_factory() as session:
        checkpoint = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        document = await session.get(Document, document_id)
        assert checkpoint is not None
        assert checkpoint.embedding is None
        assert document is not None
        assert document.rag_indexing_run_token == replacement.run_token
        assert document.processing_progress_json == {
            "phase": "embedding",
            "completed": 0,
            "total": 1,
            "unit": "chunks",
            "message": None,
        }


async def test_checkpoint_batch_and_progress_are_one_fenced_transaction(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    monkeypatch,
) -> None:
    document_id, admission = await _admit_ready(app_factory, session_factory, pdf_bytes)
    fence = _fence(admission)
    result = _result(document_id)
    plan_key = rag_embedding_plan_key(
        result,
        model_name="test-model",
        backend="torch",
        dimensions=2,
    )
    async with session_factory() as session:
        repository = RAGWorkRepository(session, _policy())
        assert await repository.claim(document_id, run_token=admission.run_token)
        await repository.claim_embedding_plan(fence=fence, plan_key=plan_key)
        await RAGCheckpointRepository(session).load_or_create_chunk_embeddings(
            result=result,
            fence=fence,
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(ValueError, match="non-finite"):
            await RAGCheckpointRepository(session).store_chunk_embeddings(
                embeddings={"chunk_0": [float("nan"), 0.0]},
                fence=fence,
                completed=1,
                total=2,
                expected_dimensions=2,
            )
        await session.rollback()

    async with session_factory() as session:

        async def fail_progress(*_args, **_kwargs) -> None:
            raise RuntimeError("progress write failed")

        with monkeypatch.context() as patch:
            patch.setattr(RAGWorkRepository, "store_progress", fail_progress)
            with pytest.raises(RuntimeError, match="progress write failed"):
                await RAGCheckpointRepository(session).store_chunk_embeddings(
                    embeddings={"chunk_0": [1.0, 0.0]},
                    fence=fence,
                    completed=1,
                    total=2,
                    expected_dimensions=2,
                )
        await session.rollback()
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.chunk_id == "chunk_0")
        )
        assert document is not None
        assert chunk is not None
        assert chunk.embedding is None
        assert document.processing_progress_json == {
            "phase": "embedding",
            "completed": 0,
            "total": 2,
            "unit": "chunks",
            "message": None,
        }

    async with session_factory() as session:
        await RAGCheckpointRepository(session).store_chunk_embeddings(
            embeddings={"chunk_0": [1.0, 0.0]},
            fence=fence,
            completed=1,
            total=2,
            expected_dimensions=2,
        )
        await session.commit()
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.chunk_id == "chunk_0")
        )
        assert document is not None
        assert chunk is not None
        assert chunk.embedding is not None
        assert document.processing_progress_json == {
            "phase": "embedding",
            "completed": 1,
            "total": 2,
            "unit": "chunks",
            "message": None,
        }


async def test_stale_generation_cannot_checkpoint_progress(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id, admission = await _admit_ready(app_factory, session_factory, pdf_bytes)
    fence = _fence(admission)
    async with session_factory() as session:
        assert await RAGWorkRepository(session, _policy()).claim(
            document_id, run_token=admission.run_token
        )
        document = await session.get(Document, document_id)
        assert document is not None
        from uuid import uuid4

        document.pipeline_generation_id = uuid4()
        await session.commit()
    async with session_factory() as session:
        with pytest.raises(RAGOwnershipLostError):
            await RAGWorkRepository(session).store_progress(
                fence=fence,
                completed=0,
                total=1,
            )
