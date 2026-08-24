from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import RagChunkDraft, RagIndexingResult
from app.rag.models import DocumentChunk
from app.rag.ownership import (
    RAGAdmissionOutcome,
    RAGCheckpointFence,
    RAGExecutionFence,
    RAGOwnershipLostError,
    RAGWorkRepository,
    rag_embedding_plan_key,
)
from app.rag.repository import RAGCheckpointRepository
import app.rag.repository as rag_repository
from app.rag.chunking.contracts import (
    RAGChunkingConfig,
    RagChunkerSnapshot,
    RagStatementSpanMatchCounts,
    RagStatementSpanValidationSnapshot,
)
from doc_processing.layout.artifacts.pdf_line_index import PDF_LINE_INDEX_VERSION
from tests.app.factories import AppTestFactory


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
                markdown_start_offset=index * 10,
                markdown_end_offset=index * 10 + 7,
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
        document.status = DocumentStatus.statements_ready
        admission = await RAGWorkRepository(session).admit_prepared_handoff(
            document_id,
            expected_generation_id=document.pipeline_generation_id,
        )
        assert admission is not None
        await session.commit()
    return document_id, admission


def _fence(admission) -> RAGExecutionFence:
    return RAGExecutionFence(
        document_id=admission.document.id,
        pipeline_generation_id=admission.pipeline_generation_id,
        run_token=admission.run_token,
    )


def _checkpoint_fence(
    fence: RAGExecutionFence,
    plan_key: str = "a" * 64,
) -> RAGCheckpointFence:
    return RAGCheckpointFence(
        document_id=fence.document_id,
        pipeline_generation_id=fence.pipeline_generation_id,
        run_token=fence.run_token,
        embedding_plan_key=plan_key,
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
    assert baseline != rag_embedding_plan_key(
        result.model_copy(
            update={
                "chunker": RagChunkerSnapshot(
                    version="new-chunker",
                    config=result.chunker.config,
                )
            }
        ),
        model_name="model-a",
        backend="torch",
        dimensions=2,
    )
    assert baseline != rag_embedding_plan_key(
        result.model_copy(
            update={
                "chunker": RagChunkerSnapshot(
                    version=result.chunker.version,
                    config=RAGChunkingConfig(max_chars=121, min_chunk_chars=0),
                )
            }
        ),
        model_name="model-a",
        backend="torch",
        dimensions=2,
    )


async def test_automatic_handoff_joins_and_explicit_resume_replaces(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id, first = await _admit_ready(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        joined = await RAGWorkRepository(session).admit_prepared_handoff(
            document_id,
            expected_generation_id=first.pipeline_generation_id,
        )
        assert joined is not None
        assert joined.outcome == RAGAdmissionOutcome.joined
        assert joined.should_dispatch
        assert joined.run_token == first.run_token

        document = joined.document
        document.rag_embedding_plan_key = "a" * 64
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="checkpoint",
                text="Checkpoint",
                search_text="checkpoint",
                markdown_start_offset=0,
                markdown_end_offset=10,
                statement_part_memberships_json=[],
                embedding=[1.0, *([0.0] * 1023)],
            )
        )
        await session.commit()

    async with session_factory() as session:
        resumed = await RAGWorkRepository(session).resume(document_id)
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


@pytest.mark.parametrize(
    "state",
    [
        RAGIndexingState.queued,
        RAGIndexingState.active,
        RAGIndexingState.interrupted,
    ],
)
async def test_explicit_resume_replaces_every_recoverable_state_and_keeps_checkpoint(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    state: RAGIndexingState,
) -> None:
    document_id, first = await _admit_ready(app_factory, session_factory, pdf_bytes)
    progress = {
        "phase": "embedding",
        "completed": 1,
        "total": 2,
    }
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.rag_indexing_state = state
        document.status = (
            DocumentStatus.indexing_failed
            if state is RAGIndexingState.interrupted
            else DocumentStatus.indexing_pending
        )
        document.rag_embedding_plan_key = "a" * 64
        document.processing_progress_json = progress
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="paid",
                text="Paid checkpoint",
                search_text="paid checkpoint",
                markdown_start_offset=0,
                markdown_end_offset=15,
                statement_part_memberships_json=[],
                embedding=[1.0, *([0.0] * 1023)],
            )
        )
        await session.commit()

    async with session_factory() as session:
        resumed = await RAGWorkRepository(session).resume(document_id)
        assert resumed is not None
        assert resumed.outcome is RAGAdmissionOutcome.resumed
        assert resumed.run_token != first.run_token
        assert resumed.document.rag_embedding_plan_key == "a" * 64
        assert resumed.document.processing_progress_json == progress
        checkpoint = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert checkpoint is not None
        assert checkpoint.embedding is not None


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
        document.status = DocumentStatus.statements_ready
        artifact.ocr_revision = 0
        admission = await RAGWorkRepository(session).admit_prepared_handoff(
            document_id,
            expected_generation_id=document.pipeline_generation_id,
        )

    assert admission is not None
    assert admission.outcome == RAGAdmissionOutcome.admitted


@pytest.mark.parametrize(
    "status",
    [DocumentStatus.ocr_ready, DocumentStatus.indexing_failed],
)
async def test_explicit_resume_rejects_status_without_rag_authority(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    status: DocumentStatus,
) -> None:
    _, document_id = await app_factory.create_project_with_ocr_document(
        source_pdf=pdf_bytes
    )
    progress = {
        "phase": "embedding",
        "completed": 1,
        "total": 2,
    }
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = status
        document.processing_progress_json = progress
        document.rag_embedding_plan_key = "a" * 64
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="preserved",
                text="Preserved",
                search_text="preserved",
                markdown_start_offset=0,
                markdown_end_offset=9,
                statement_part_memberships_json=[],
                embedding=[1.0, *([0.0] * 1023)],
            )
        )
        await session.commit()

    async with session_factory() as session:
        assert await RAGWorkRepository(session).resume(document_id) is None
        document = await session.get(Document, document_id)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert document is not None
        assert document.rag_indexing_state is None
        assert document.rag_indexing_run_token is None
        assert document.rag_embedding_plan_key == "a" * 64
        assert document.processing_progress_json == progress
        assert chunk is not None
        assert chunk.embedding is not None


async def test_claim_allows_only_explicit_broker_redelivery_of_active_token(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id, admission = await _admit_ready(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        repository = RAGWorkRepository(session)
        assert await repository.claim(
            document_id,
            run_token=admission.run_token,
            expected_generation_id=admission.pipeline_generation_id,
        )
        await session.commit()
    async with session_factory() as session:
        repository = RAGWorkRepository(session)
        assert not await repository.claim(
            document_id,
            run_token=admission.run_token,
            expected_generation_id=admission.pipeline_generation_id,
        )
        assert await repository.claim(
            document_id,
            run_token=admission.run_token,
            expected_generation_id=admission.pipeline_generation_id,
            redelivered=True,
        )


@pytest.mark.postgres_concurrency
async def test_two_postgres_sessions_converge_on_one_rag_owner(
    postgres_database,
) -> None:
    """Real row locks serialize admit/resume; only the durable token can claim."""

    document_id = uuid4()
    factory = async_sessionmaker(
        postgres_database.engine,
        expire_on_commit=False,
    )
    async with factory() as session:
        document = Document(
            id=document_id,
            title="Concurrent RAG",
            original_filename="concurrent.pdf",
            status=DocumentStatus.statements_ready,
        )
        session.add(document)
        await session.flush()
        generation_id = document.pipeline_generation_id
        session.add(
            DocumentArtifact(
                document_id=document_id,
                source_pdf=b"%PDF-1.4 concurrent",
                ocr_markdown="Theorem 1.",
                ocr_blocks_json=[],
                pdf_line_index_json={},
                pdf_line_index_version=PDF_LINE_INDEX_VERSION,
            )
        )
        await session.commit()

    async def admit(barrier: asyncio.Barrier):
        async with factory() as session:
            await barrier.wait()
            admission = await RAGWorkRepository(session).admit_prepared_handoff(
                document_id,
                expected_generation_id=generation_id,
            )
            await session.commit()
            assert admission is not None
            return admission

    admit_barrier = asyncio.Barrier(2)
    first_admit, second_admit = await asyncio.gather(
        admit(admit_barrier),
        admit(admit_barrier),
    )
    assert {first_admit.outcome, second_admit.outcome} == {
        RAGAdmissionOutcome.admitted,
        RAGAdmissionOutcome.joined,
    }
    assert first_admit.run_token == second_admit.run_token

    async def claim(run_token, barrier: asyncio.Barrier) -> bool:
        async with factory() as session:
            await barrier.wait()
            claimed = await RAGWorkRepository(session).claim(
                document_id,
                run_token=run_token,
                expected_generation_id=generation_id,
            )
            await session.commit()
            return claimed

    shared_token = first_admit.run_token
    claim_barrier = asyncio.Barrier(2)
    initial_claims = await asyncio.gather(
        claim(shared_token, claim_barrier),
        claim(shared_token, claim_barrier),
    )
    assert sorted(initial_claims) == [False, True]

    async with factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.indexing_failed
        document.rag_indexing_state = RAGIndexingState.interrupted
        await session.commit()

    async def resume(barrier: asyncio.Barrier):
        async with factory() as session:
            await barrier.wait()
            admission = await RAGWorkRepository(session).resume(document_id)
            await session.commit()
            assert admission is not None
            return admission

    resume_barrier = asyncio.Barrier(2)
    resumed = await asyncio.gather(
        resume(resume_barrier),
        resume(resume_barrier),
    )
    assert all(item.outcome is RAGAdmissionOutcome.resumed for item in resumed)
    assert len({item.run_token for item in resumed}) == 2

    claim_barrier = asyncio.Barrier(2)
    resumed_claims = await asyncio.gather(
        claim(resumed[0].run_token, claim_barrier),
        claim(resumed[1].run_token, claim_barrier),
    )
    assert sorted(resumed_claims) == [False, True]
    winner = resumed[resumed_claims.index(True)]
    loser = resumed[resumed_claims.index(False)]

    async with factory() as session:
        loser_mutated = await RAGWorkRepository(session).fail_if_owned(
            fence=RAGExecutionFence(
                document_id=document_id,
                pipeline_generation_id=generation_id,
                run_token=loser.run_token,
            )
        )
        await session.commit()
    assert loser_mutated is False

    async with factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.rag_indexing_run_token == winner.run_token
    assert document.rag_indexing_state is RAGIndexingState.active
    assert document.status is DocumentStatus.indexing_pending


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
        dimensions=1024,
    )
    async with session_factory() as session:
        repository = RAGWorkRepository(session)
        assert await repository.claim(
            document_id,
            run_token=admission.run_token,
            expected_generation_id=admission.pipeline_generation_id,
        )
        checkpoint_fence = await repository.claim_embedding_plan(
            fence=fence, plan_key=plan_key
        )
        await RAGCheckpointRepository(session).load_or_create_chunk_embeddings(
            result=result,
            fence=checkpoint_fence,
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(ValueError, match="non-finite"):
            await RAGCheckpointRepository(session).store_chunk_embeddings(
                embeddings={"chunk_0": [float("nan"), *([0.0] * 1023)]},
                fence=_checkpoint_fence(fence, plan_key),
                completed=1,
                total=2,
                expected_dimensions=1024,
            )
        await session.rollback()

    async with session_factory() as session:

        def fail_progress(*_args, **_kwargs):
            raise RuntimeError("progress write failed")

        with monkeypatch.context() as patch:
            patch.setattr(rag_repository, "embedding_progress", fail_progress)
            with pytest.raises(RuntimeError, match="progress write failed"):
                await RAGCheckpointRepository(session).store_chunk_embeddings(
                    embeddings={"chunk_0": [1.0, *([0.0] * 1023)]},
                    fence=_checkpoint_fence(fence, plan_key),
                    completed=1,
                    total=2,
                    expected_dimensions=1024,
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
        }

    async with session_factory() as session:
        await RAGCheckpointRepository(session).store_chunk_embeddings(
            embeddings={"chunk_0": [1.0, *([0.0] * 1023)]},
            fence=_checkpoint_fence(fence, plan_key),
            completed=1,
            total=2,
            expected_dimensions=1024,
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
        }


async def test_replaced_token_cannot_mutate_the_resumed_run(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id, first = await _admit_ready(app_factory, session_factory, pdf_bytes)
    old_fence = _fence(first)
    async with session_factory() as session:
        repository = RAGWorkRepository(session)
        assert await repository.claim(
            document_id,
            run_token=first.run_token,
            expected_generation_id=first.pipeline_generation_id,
        )
        await session.commit()
    async with session_factory() as session:
        replacement = await RAGWorkRepository(session).resume(document_id)
        assert replacement is not None
        await session.commit()

    async with session_factory() as session:
        repository = RAGWorkRepository(session)
        with pytest.raises(RAGOwnershipLostError):
            await RAGCheckpointRepository(session).store_chunk_embeddings(
                embeddings={"chunk_0": [1.0, *([0.0] * 1023)]},
                fence=_checkpoint_fence(old_fence),
                completed=1,
                total=1,
                expected_dimensions=1024,
            )
        with pytest.raises(RAGOwnershipLostError):
            await repository.complete(fence=old_fence)
        assert not await repository.fail_if_owned(fence=old_fence)
        assert not await repository.interrupt_if_current(fence=old_fence)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.rag_indexing_run_token == replacement.run_token
        assert document.rag_indexing_state is RAGIndexingState.queued
        assert document.processing_progress_json is None


async def test_checkpoint_discard_rolls_back_plan_chunks_and_progress_together(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id, admission = await _admit_ready(app_factory, session_factory, pdf_bytes)
    fence = _fence(admission)
    progress = {
        "phase": "embedding",
        "completed": 1,
        "total": 2,
    }
    async with session_factory() as session:
        repository = RAGWorkRepository(session)
        assert await repository.claim(
            document_id,
            run_token=admission.run_token,
            expected_generation_id=admission.pipeline_generation_id,
        )
        document = await session.get(Document, document_id)
        assert document is not None
        document.rag_embedding_plan_key = "a" * 64
        document.processing_progress_json = progress
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="checkpoint",
                text="Checkpoint",
                search_text="checkpoint",
                markdown_start_offset=0,
                markdown_end_offset=10,
                statement_part_memberships_json=[],
                embedding=[1.0, *([0.0] * 1023)],
            )
        )
        await session.commit()

    async with session_factory() as session:
        assert await RAGWorkRepository(session).fail_if_owned(
            fence=fence,
            discard_checkpoint=True,
        )
        document = await session.get(Document, document_id)
        chunks = list(
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        )
        assert document is not None
        assert document.rag_embedding_plan_key is None
        assert document.processing_progress_json is None
        assert chunks == []
        await session.rollback()

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert document is not None
        assert document.status is DocumentStatus.indexing_pending
        assert document.rag_indexing_state is RAGIndexingState.active
        assert document.rag_embedding_plan_key == "a" * 64
        assert document.processing_progress_json == progress
        assert chunk is not None
        assert chunk.embedding is not None


async def test_stale_generation_cannot_checkpoint_progress(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id, admission = await _admit_ready(app_factory, session_factory, pdf_bytes)
    fence = _fence(admission)
    async with session_factory() as session:
        assert await RAGWorkRepository(session).claim(
            document_id,
            run_token=admission.run_token,
            expected_generation_id=admission.pipeline_generation_id,
        )
        document = await session.get(Document, document_id)
        assert document is not None
        from uuid import uuid4

        document.pipeline_generation_id = uuid4()
        await session.commit()
    async with session_factory() as session:
        with pytest.raises(RAGOwnershipLostError):
            await RAGCheckpointRepository(session).store_chunk_embeddings(
                embeddings={"missing": [1.0, *([0.0] * 1023)]},
                fence=_checkpoint_fence(fence),
                completed=0,
                total=1,
                expected_dimensions=1024,
            )
