from __future__ import annotations

import asyncio
from uuid import UUID

import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.alignment.rebuild import AlignmentIndexRebuilder
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.ingestion.ingest import DocumentIngestService
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.ocr_providers.contracts import (
    OcrParseResult,
    OcrProviderIdentity,
)
from app.observability.pipeline import PipelineTaskOutcome
from app.rag.drafts import RagChunkDraft, RagIndexingResult
from app.rag.models import DocumentChunk
from app.rag.ownership import (
    RAGAdmissionOutcome,
    RAGExecutionFence,
    RAGOwnershipLostError,
    RAGWorkRepository,
    rag_embedding_plan_key,
)
from app.rag.repository import (
    RAGCheckpointRepository,
    RAGIndexingSourceStaleError,
    RAGRepository,
    _document_chunk_from_draft,
)
from app.statement_index.models import DocumentStatement
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from app.rag.chunking.contracts import (
    RAGChunkingConfig,
    RagChunkerSnapshot,
    RagStatementSpanMatchCounts,
    RagStatementSpanValidationSnapshot,
)
from tests.app.factories import AppTestFactory, default_ocr_source_pdf
from tests.alignment_fixtures import alignment_source_fixture
from tests.ocr_fixtures import canonical_ocr_payload


pytestmark = pytest.mark.postgres


def _factory(postgres_database) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(
        postgres_database.engine,
        expire_on_commit=False,
    )


class _TwoPartyBarrier:
    def __init__(self) -> None:
        self._arrived = 0
        self._lock = asyncio.Lock()
        self._release = asyncio.Event()

    async def wait(self) -> None:
        async with self._lock:
            self._arrived += 1
            if self._arrived == 2:
                self._release.set()
        await asyncio.wait_for(self._release.wait(), timeout=10)


class _CanonicalProvider:
    identity = OcrProviderIdentity(name="postgres-fake", version="1")

    async def ensure_ready(self, *, verify_generation: bool = True) -> None:
        assert verify_generation is False

    async def parse_pdf(self, _source_pdf: bytes) -> OcrParseResult:
        return OcrParseResult(
            content=CanonicalOcrContent(
                markdown="# Replacement OCR",
                blocks=canonical_ocr_payload("Replacement OCR", index=2),
            )
        )

    def runtime_diagnostic_fields(
        self,
        *,
        verify_generation: bool,
    ) -> dict[str, object]:
        return {"verify_generation": verify_generation}


class _PausedCanonicalProvider(_CanonicalProvider):
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.resume = asyncio.Event()

    async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
        self.started.set()
        await asyncio.wait_for(self.resume.wait(), timeout=10)
        return await super().parse_pdf(source_pdf)


def _rag_result(document_id: UUID, *, ocr_revision: int):
    result = RagIndexingResult(
        document_id=document_id,
        ocr_revision=ocr_revision,
        chunker=RagChunkerSnapshot(
            version="postgres-contract",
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
        chunks=(
            RagChunkDraft(
                chunk_id="stale",
                text="Stale text.",
                search_text="stale text",
                source_offsets={"start": 10, "end": 40},
                markdown_start_offset=10,
                markdown_end_offset=40,
                markdown_start_line=3,
                markdown_end_line=5,
                page_start_index=1,
                page_end_index=2,
                page_indices=[2, 1, 2],
                pdf_regions=({"page_index": 2, "bbox_2d": (5, 6, 7, 8)},),
                line_regions=(
                    {"page_index": 2, "bbox_2d": (1, 2, 3, 4)},
                    {"page_index": 2, "block_index": 4, "line_index": 5},
                ),
                statement_indices=[7, 3, 7],
                math_spans=("inline_math", "display_math"),
                oversized=True,
            ),
        ),
    )
    dimensions = get_settings().pgvector_dimensions
    return result.with_embeddings(
        [[0.1] * dimensions],
        expected_dimensions=dimensions,
    )


async def _wait_for_event_or_task_failure(
    event: asyncio.Event,
    task: asyncio.Task[None],
) -> None:
    """Reach a task pause point or surface an earlier task failure."""

    event_waiter = asyncio.create_task(event.wait())
    try:
        done, _pending = await asyncio.wait(
            (event_waiter, task),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if task in done:
            await task
            raise AssertionError("Background task completed before its pause point.")
        await event_waiter
    finally:
        if not event_waiter.done():
            event_waiter.cancel()
        await asyncio.gather(event_waiter, return_exceptions=True)


async def test_postgres_concurrent_statement_retries_both_publish_repair_work(
    postgres_database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _factory(postgres_database)
    app_factory = AppTestFactory(factory)
    document_id = await app_factory.create_ocr_ready_document()
    async with factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.statement_failed
        await session.commit()

    barrier = _TwoPartyBarrier()
    original = (
        DocumentPipelineStateService.mark_statement_extraction_pending_if_resumable
    )

    async def synchronized_update(self, claimed_document_id):
        await barrier.wait()
        return await original(self, claimed_document_id)

    monkeypatch.setattr(
        DocumentPipelineStateService,
        "mark_statement_extraction_pending_if_resumable",
        synchronized_update,
    )

    async def retry():
        async with factory() as session:
            admission = await DocumentIngestService(
                session
            ).mark_statement_extraction_pending_for_resume(document_id)
            await session.commit()
            return admission

    first, second = await asyncio.wait_for(asyncio.gather(retry(), retry()), timeout=15)

    assert first.should_enqueue is second.should_enqueue is True
    assert (
        first.document.status
        == second.document.status
        == (DocumentStatus.statements_pending)
    )


async def test_postgres_concurrent_ocr_retry_admits_exactly_one_enqueue(
    postgres_database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _factory(postgres_database)
    app_factory = AppTestFactory(factory)
    document_id = await app_factory.create_document(status=DocumentStatus.indexed)
    await app_factory.add_artifact(document_id, source_pdf=b"%PDF legacy retry")
    async with factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.pdf_line_index_json = None
        artifact.pdf_line_index_version = None
        await session.commit()

    barrier = _TwoPartyBarrier()
    original = DocumentPipelineStateService.mark_ocr_pending_if_retryable

    async def synchronized_update(self, claimed_document_id):
        await barrier.wait()
        return await original(self, claimed_document_id)

    monkeypatch.setattr(
        DocumentPipelineStateService,
        "mark_ocr_pending_if_retryable",
        synchronized_update,
    )

    async def retry():
        async with factory() as session:
            admission = await DocumentIngestService(session).mark_ocr_pending_for_retry(
                document_id
            )
            await session.commit()
            return admission

    first, second = await asyncio.wait_for(asyncio.gather(retry(), retry()), timeout=15)

    assert sum(result.should_enqueue for result in (first, second)) == 1
    assert {result.document.status for result in (first, second)} == {
        DocumentStatus.ocr_pending
    }


async def test_postgres_explicit_rag_retries_replace_in_document_lock_order(
    postgres_database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _factory(postgres_database)
    app_factory = AppTestFactory(factory)
    document_id = await app_factory.create_statement_ready_document()
    async with factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        admission = await RAGWorkRepository(session).admit_prepared_handoff(
            document_id,
            expected_generation_id=document.pipeline_generation_id,
        )
        assert admission is not None
        await session.commit()

    barrier = _TwoPartyBarrier()
    original = RAGWorkRepository.resume

    async def synchronized_admit(self, claimed_document_id, **kwargs):
        await barrier.wait()
        return await original(self, claimed_document_id, **kwargs)

    monkeypatch.setattr(
        RAGWorkRepository,
        "resume",
        synchronized_admit,
    )

    async def retry():
        async with factory() as session:
            admission = await DocumentIngestService(session).mark_rag_pending_for_retry(
                document_id
            )
            await session.commit()
            return admission

    first, second = await asyncio.wait_for(asyncio.gather(retry(), retry()), timeout=15)

    assert first.outcome is second.outcome is RAGAdmissionOutcome.resumed
    assert first.run_token != second.run_token

    async with factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.rag_indexing_state == RAGIndexingState.queued
        assert document.rag_indexing_run_token in {first.run_token, second.run_token}


async def test_postgres_checkpoint_hydrates_pgvector_as_builtin_floats(
    postgres_database,
) -> None:
    factory = _factory(postgres_database)
    app_factory = AppTestFactory(factory)
    document_id = await app_factory.create_statement_ready_document()
    result = RagIndexingResult(
        document_id=document_id,
        ocr_revision=1,
        chunker=RagChunkerSnapshot(
            version="postgres-checkpoint",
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
        chunks=(
            RagChunkDraft(
                chunk_id="checkpoint",
                text="Checkpoint vector.",
                search_text="checkpoint vector",
                pdf_regions=(),
                line_regions=(),
            ),
        ),
    )
    dimensions = get_settings().pgvector_dimensions
    expected_embedding = [0.25] * dimensions

    async with factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        ownership = RAGWorkRepository(session)
        admission = await ownership.admit_prepared_handoff(
            document_id,
            expected_generation_id=document.pipeline_generation_id,
        )
        assert admission is not None
        assert await ownership.claim(
            document_id,
            run_token=admission.run_token,
            expected_generation_id=admission.pipeline_generation_id,
        )
        fence = RAGExecutionFence(
            document_id=document_id,
            pipeline_generation_id=admission.pipeline_generation_id,
            run_token=admission.run_token,
        )
        await ownership.claim_embedding_plan(
            fence=fence,
            plan_key=rag_embedding_plan_key(
                result,
                model_name=get_settings().embedding_model_name,
                backend=get_settings().embedding_backend,
                dimensions=dimensions,
            ),
        )
        checkpoint = RAGCheckpointRepository(session)
        assert await checkpoint.load_or_create_chunk_embeddings(
            result=result,
            fence=fence,
        ) == {"checkpoint": None}
        await checkpoint.store_chunk_embeddings(
            embeddings={"checkpoint": expected_embedding},
            fence=fence,
            completed=1,
            total=1,
            expected_dimensions=dimensions,
        )
        await session.commit()

    async with factory() as session:
        hydrated = await RAGCheckpointRepository(
            session
        ).load_or_create_chunk_embeddings(
            result=result,
            fence=fence,
        )

    embedding = hydrated["checkpoint"]
    assert embedding == expected_embedding
    assert embedding is not None
    assert all(type(component) is float for component in embedding)
    embedded = result.with_embeddings(
        [embedding],
        expected_dimensions=dimensions,
    )
    assert embedded.chunks[0].embedding == tuple(expected_embedding)


async def test_postgres_resume_fences_waiting_stale_batch_without_deadlock(
    postgres_database,
) -> None:
    factory = _factory(postgres_database)
    app_factory = AppTestFactory(factory)
    document_id = await app_factory.create_statement_ready_document()
    dimensions = get_settings().pgvector_dimensions
    result = RagIndexingResult(
        document_id=document_id,
        ocr_revision=1,
        chunker=RagChunkerSnapshot(
            version="postgres-lock-order",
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
        chunks=(
            RagChunkDraft(
                chunk_id="checkpoint",
                text="Checkpoint vector.",
                search_text="checkpoint vector",
                pdf_regions=(),
                line_regions=(),
            ),
        ),
    )
    async with factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        ownership = RAGWorkRepository(session)
        admission = await ownership.admit_prepared_handoff(
            document_id,
            expected_generation_id=document.pipeline_generation_id,
        )
        assert admission is not None
        assert await ownership.claim(
            document_id,
            run_token=admission.run_token,
            expected_generation_id=admission.pipeline_generation_id,
        )
        fence = RAGExecutionFence(
            document_id=document_id,
            pipeline_generation_id=admission.pipeline_generation_id,
            run_token=admission.run_token,
        )
        await ownership.claim_embedding_plan(
            fence=fence,
            plan_key=rag_embedding_plan_key(
                result,
                model_name=get_settings().embedding_model_name,
                backend=get_settings().embedding_backend,
                dimensions=dimensions,
            ),
        )
        await RAGCheckpointRepository(session).load_or_create_chunk_embeddings(
            result=result,
            fence=fence,
        )
        await session.commit()

    resume_has_lock = asyncio.Event()
    release_resume = asyncio.Event()

    async def replace_run():
        async with factory() as session:
            replacement = await RAGWorkRepository(session).resume(document_id)
            assert replacement is not None
            resume_has_lock.set()
            await asyncio.wait_for(release_resume.wait(), timeout=10)
            await session.commit()
            return replacement

    async def write_stale_batch() -> None:
        async with factory() as session:
            await RAGCheckpointRepository(session).store_chunk_embeddings(
                embeddings={"checkpoint": [0.5] * dimensions},
                fence=fence,
                completed=1,
                total=1,
                expected_dimensions=dimensions,
            )
            await session.commit()

    replacement_task = asyncio.create_task(replace_run())
    stale_task: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(resume_has_lock.wait(), timeout=10)
        stale_task = asyncio.create_task(write_stale_batch())
        release_resume.set()
        replacement = await asyncio.wait_for(replacement_task, timeout=10)
        with pytest.raises(RAGOwnershipLostError, match="no longer owns active work"):
            await asyncio.wait_for(stale_task, timeout=10)
    finally:
        release_resume.set()
        for task in (replacement_task, stale_task):
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async with factory() as session:
        document = await session.get(Document, document_id)
        checkpoint = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert document is not None
        assert checkpoint is not None
        assert document.rag_indexing_run_token == replacement.run_token
        assert document.processing_progress_json == {
            "phase": "embedding",
            "completed": 0,
            "total": 1,
        }
        assert checkpoint.embedding is None


async def test_postgres_stale_ocr_publication_preserves_newer_source(
    postgres_database,
) -> None:
    factory = _factory(postgres_database)
    app_factory = AppTestFactory(factory)
    source_pdf = default_ocr_source_pdf()
    document_id = await app_factory.create_ocr_pending_document(
        source_pdf=source_pdf,
    )
    async with factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        expected_generation_id = document.pipeline_generation_id
    provider = _PausedCanonicalProvider()
    processing = asyncio.create_task(
        DocumentOcrService(
            factory,
            provider=provider,
            settings=get_settings(),
        ).process_document(
            document_id,
            expected_generation_id=expected_generation_id,
        )
    )
    try:
        await asyncio.wait_for(provider.started.wait(), timeout=10)

        newer_pdf = source_pdf + b"\n% newer revision"
        newer_blocks = canonical_ocr_payload("Newer OCR", index=8)
        async with factory() as session:
            state = DocumentPipelineStateService(session)
            replacement_generation_id = await state.begin_fresh_pipeline_generation(
                document_id
            )
            await state.update_status(
                document_id,
                DocumentStatus.ocr_pending,
                expected_generation_id=replacement_generation_id,
            )
            await session.commit()
        await app_factory.add_artifact(
            document_id,
            source_pdf=newer_pdf,
            ocr_markdown="# Newer OCR",
            ocr_blocks_json=newer_blocks,
            rag_manifest_json={"revision": "newer"},
        )

        provider.resume.set()
        assert (
            await asyncio.wait_for(processing, timeout=10)
            is PipelineTaskOutcome.SKIPPED_STALE_GENERATION
        )
    finally:
        provider.resume.set()
        if not processing.done():
            processing.cancel()
            await asyncio.gather(processing, return_exceptions=True)

    async with factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
    assert document is not None
    assert artifact is not None
    assert document.status == DocumentStatus.ocr_pending
    assert artifact.source_pdf == newer_pdf
    assert artifact.ocr_markdown == "# Newer OCR"
    assert artifact.ocr_blocks_json == newer_blocks
    assert artifact.rag_manifest_json == {"revision": "newer"}


async def test_postgres_stale_rag_publication_preserves_newer_graph(
    postgres_database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _factory(postgres_database)
    app_factory = AppTestFactory(factory)
    document_id = await app_factory.create_ocr_ready_document()
    async with factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        document.status = DocumentStatus.indexing_pending
        stale_result = _rag_result(
            document_id,
            ocr_revision=artifact.ocr_revision,
        )
        stale_chunk = stale_result.chunks[0]
        session.add(
            _document_chunk_from_draft(
                document_id=document_id,
                chunk=stale_chunk,
                embedding=list(stale_chunk.embedding),
            )
        )
        await session.commit()

    claim_reached = asyncio.Event()
    resume_claim = asyncio.Event()
    original_claim = RAGRepository._store_manifest_for_current_ocr_revision

    async def paused_claim(self, *, result):
        claim_reached.set()
        await asyncio.wait_for(resume_claim.wait(), timeout=10)
        return await original_claim(self, result=result)

    monkeypatch.setattr(
        RAGRepository,
        "_store_manifest_for_current_ocr_revision",
        paused_claim,
    )

    async def publish_stale() -> None:
        async with factory() as session:
            with pytest.raises(RAGIndexingSourceStaleError):
                await RAGRepository(session).store_rag_result(result=stale_result)

    stale_task = asyncio.create_task(publish_stale())
    try:
        async with asyncio.timeout(10):
            await _wait_for_event_or_task_failure(claim_reached, stale_task)
            async with factory() as session:
                document = await session.get(Document, document_id)
                artifact = await session.get(DocumentArtifact, document_id)
                assert document is not None
                assert artifact is not None
                artifact.ocr_markdown = "# Newer source"
                artifact.ocr_blocks_json = canonical_ocr_payload(
                    "Newer source", index=7
                )
                artifact.rag_manifest_json = {"revision": "newer"}
                artifact.ocr_revision += 1
                document.status = DocumentStatus.indexed
                await session.execute(
                    delete(DocumentChunk).where(
                        DocumentChunk.document_id == document_id
                    )
                )
                session.add(
                    DocumentChunk(
                        document_id=document_id,
                        chunk_id="newer",
                        text="Newer text.",
                        search_text="newer text",
                    )
                )
                await session.commit()
            resume_claim.set()
            await stale_task
    finally:
        resume_claim.set()
        if not stale_task.done():
            stale_task.cancel()
        await asyncio.gather(stale_task, return_exceptions=True)

    async with factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        chunk_ids = list(
            await session.scalars(
                select(DocumentChunk.chunk_id).where(
                    DocumentChunk.document_id == document_id
                )
            )
        )
    assert document is not None
    assert artifact is not None
    assert document.status == DocumentStatus.indexed
    assert artifact.rag_manifest_json == {"revision": "newer"}
    assert chunk_ids == ["newer"]


async def test_postgres_ocr_alignment_failure_rolls_back_old_graph(
    postgres_database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _factory(postgres_database)
    app_factory = AppTestFactory(factory)
    replacement = alignment_source_fixture("Replacement OCR")
    document_id = await app_factory.create_ocr_ready_document(
        source_pdf=replacement.source_pdf,
        ocr_markdown="# Old OCR",
        ocr_blocks_json=canonical_ocr_payload("Old OCR", index=1),
    )
    async with factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        expected_generation_id = document.pipeline_generation_id
        document.status = DocumentStatus.ocr_pending
        artifact.rag_manifest_json = {"revision": "old"}
        session.add_all(
            [
                DocumentStatement(
                    document_id=document_id,
                    statement_index=0,
                    statement_type="Lemma",
                    system_number="1",
                    statement_text="Old statement.",
                    markdown_start_offset=0,
                    markdown_end_offset=1,
                ),
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="old",
                    text="Old chunk.",
                    search_text="old chunk",
                ),
                DocumentAlignmentPage(
                    document_id=document_id,
                    page_index=0,
                    alignment_version=1,
                    pipeline_generation_id=document.pipeline_generation_id,
                    alignment_json={"owner": "old"},
                ),
            ]
        )
        await session.commit()

    class _FixtureProvider(_CanonicalProvider):
        async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
            assert source_pdf == replacement.source_pdf
            return OcrParseResult(
                content=CanonicalOcrContent(
                    markdown=replacement.markdown_text,
                    blocks=replacement.ocr_blocks,
                )
            )

    original_build = AlignmentIndexRebuilder.rebuild_alignment_from_source

    async def build_then_fail(self, **kwargs):
        await original_build(self, **kwargs)
        raise RuntimeError("fail after real alignment replacement")

    monkeypatch.setattr(
        AlignmentIndexRebuilder,
        "rebuild_alignment_from_source",
        build_then_fail,
    )
    with pytest.raises(RuntimeError, match="real alignment replacement"):
        await DocumentOcrService(
            factory,
            provider=_FixtureProvider(),
            settings=get_settings(),
        ).process_document(
            document_id,
            expected_generation_id=expected_generation_id,
        )

    async with factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        statement = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        alignment = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 0},
        )

    assert document is not None
    assert artifact is not None
    assert document.status == DocumentStatus.failed
    assert artifact.ocr_markdown == "# Old OCR"
    assert artifact.rag_manifest_json == {"revision": "old"}
    assert statement is not None and statement.statement_text == "Old statement."
    assert chunk is not None and chunk.chunk_id == "old"
    assert alignment is not None and alignment.alignment_json == {"owner": "old"}
