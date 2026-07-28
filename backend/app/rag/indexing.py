"""Application service for building, embedding, and persisting RAG chunks.

Each stage is recorded separately so ingestion telemetry can distinguish input
load, chunking, embedding, and vector-write failures for one document.
"""

from __future__ import annotations

import asyncio
import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import EmbeddingBackend, Settings
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
    indexing_progress,
)
from app.documents.ocr_source import (
    PdfBackedOcrLayoutSource,
    alignment_observability_payload,
    load_pdf_backed_ocr_layout_source,
)
from app.observability.contracts import CorrelationSnapshot
from app.rag.embeddings import EmbeddingRuntime
from app.rag.drafts import (
    RagChunkDraft,
    RagEmbeddedIndexingResult,
    RagIndexingResult,
    RagSourceSnapshot,
)
from app.observability.stage_recorder import (
    ObservedStageExceptionStatus,
    PipelineStageRecorder,
    run_observed_stage,
)
from app.rag.observability import rag_stage_recorder
from app.rag.repository import (
    RAGCheckpointRepository,
    RAGIndexingSourceStaleError,
    RAGRepository,
)
from app.rag.ownership import (
    RAGAuthorityInvariantError,
    RAGExecutionFence,
    RAGLeasePolicy,
    RAGOwnershipLostError,
    RAGWorkRepository,
    rag_plan_sha256,
)
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.schemas import RAGStatementSourceRecord
from doc_processing.retrieval.contracts import RAGChunkingConfig
from doc_processing.retrieval.rag_chunking import run_rag_chunking


logger = logging.getLogger(__name__)


class RAGIndexingService:
    """Coordinates RAG indexing for a document using observed pipeline stages."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings,
        lease_policy: RAGLeasePolicy,
        embedding_runtime: EmbeddingRuntime,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.lease_policy = lease_policy
        self.embedding_runtime = embedding_runtime

    async def run_rag_chunking(
        self,
        *,
        config: RAGChunkingConfig,
        fence: RAGExecutionFence,
        correlation: CorrelationSnapshot | None = None,
    ) -> RagIndexingResult:
        """Build and persist RAG chunks, returning the pre-embedding result."""

        await self._heartbeat(fence=fence)
        recorder = rag_stage_recorder(
            self.session_factory,
            self.settings,
            document_id=fence.document_id,
            correlation=correlation,
            logger=logger,
            logger_name=__name__,
        )
        ocr_layout_source, statement_records = await self._load_indexing_input_observed(
            document_id=fence.document_id,
            recorder=recorder,
        )
        result = await self._build_rag_result_observed(
            ocr_layout_source=ocr_layout_source,
            statement_records=statement_records,
            config=config,
            recorder=recorder,
        )
        if result.document_id != fence.document_id:
            raise RAGAuthorityInvariantError(
                f"RAG result document {result.document_id} does not match execution "
                f"fence document {fence.document_id}."
            )
        async with self.session_factory() as session:
            await RAGWorkRepository(session, self.lease_policy).claim_plan(
                fence=fence,
                plan_sha256=rag_plan_sha256(result),
            )
            await session.commit()
        embedded_result = await self._embed_chunks_observed(
            result=result,
            recorder=recorder,
            fence=fence,
        )
        await self._persist_chunks_mark_indexed_and_commit_observed(
            result=embedded_result,
            recorder=recorder,
            fence=fence,
        )
        return result

    async def _load_indexing_input_observed(
        self,
        *,
        document_id: UUID,
        recorder: PipelineStageRecorder,
    ) -> tuple[PdfBackedOcrLayoutSource, list[RAGStatementSourceRecord]]:
        """Load OCR layout and statement index records as one observed stage."""

        async def load_indexing_input() -> tuple[
            PdfBackedOcrLayoutSource, list[RAGStatementSourceRecord]
        ]:
            ocr_layout_source = await load_pdf_backed_ocr_layout_source(
                self.session_factory,
                document_id=document_id,
            )
            async with self.session_factory() as session:
                statement_records = await StatementIndexRepository(
                    session
                ).list_rag_sources_by_document(document_id=document_id)

            return ocr_layout_source, statement_records

        return await run_observed_stage(
            recorder=recorder,
            stage="input_load",
            started_message="RAG input load started.",
            completed_message="RAG input load completed.",
            operation=load_indexing_input,
            completed_payload=lambda value: alignment_observability_payload(value[0]),
            failed_message="RAG input load failed.",
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=DocumentPipelineDocumentMissing,
                    status="skipped",
                    message="RAG input load skipped because the document is missing.",
                    payload={"missing_document": True},
                ),
            ),
        )

    async def _build_rag_result_observed(
        self,
        *,
        ocr_layout_source: PdfBackedOcrLayoutSource,
        statement_records: list[RAGStatementSourceRecord],
        config: RAGChunkingConfig,
        recorder: PipelineStageRecorder,
    ) -> RagIndexingResult:
        """Run deterministic chunking before embeddings are attached."""

        stage = "chunking"
        ocr_source = ocr_layout_source.ocr_source

        def build_rag_result() -> RagIndexingResult:
            source = RagSourceSnapshot(
                ocr_markdown_sha256=ocr_source.ocr_markdown_sha256,
                ocr_blocks_sha256=ocr_source.ocr_blocks_sha256,
                source_pdf_sha256=ocr_source.source_pdf_sha256,
            )
            chunking_result = run_rag_chunking(
                markdown_text=ocr_source.content.markdown,
                statement_records=statement_records,
                layout_context=ocr_layout_source.layout_context,
                config=config,
            )
            return RagIndexingResult(
                document_id=ocr_source.document_id,
                source=source,
                chunker=chunking_result.chunker,
                statement_span_validation=(chunking_result.statement_span_validation),
                chunks=tuple(
                    RagChunkDraft.from_chunking_payload(chunk)
                    for chunk in chunking_result.chunks
                ),
            )

        return await run_observed_stage(
            recorder=recorder,
            stage=stage,
            started_message="RAG chunking started.",
            completed_message="RAG chunking completed.",
            operation=build_rag_result,
            completed_payload=_chunk_payload,
            failed_message="RAG chunking failed.",
        )

    async def _embed_chunks_observed(
        self,
        *,
        result: RagIndexingResult,
        recorder: PipelineStageRecorder,
        fence: RAGExecutionFence,
    ) -> RagEmbeddedIndexingResult:
        """Embed every draft chunk with the configured embedding model."""

        stage = "embedding"
        chunk_count = len(result.chunks)
        embedding_model = self.settings.embedding_model_name
        embedding_device = self.settings.embedding_device
        embedding_backend = self.settings.embedding_backend
        embedding_batch_size = self.settings.embedding_batch_size
        embedding_verbose_diagnostics = self.settings.embedding_verbose_diagnostics
        started_payload = {
            "chunk_count": chunk_count,
            "embedding_model": embedding_model,
            "embedding_device": embedding_device,
            "embedding_backend": embedding_backend,
            "embedding_batch_size": embedding_batch_size,
            "embedding_verbose_diagnostics": embedding_verbose_diagnostics,
        }
        return await run_observed_stage(
            recorder=recorder,
            stage=stage,
            started_message="RAG embedding started.",
            completed_message="RAG embedding completed.",
            operation=lambda: self._embed_chunks(
                result,
                embedding_model=embedding_model,
                embedding_device=embedding_device,
                embedding_backend=embedding_backend,
                embedding_batch_size=embedding_batch_size,
                embedding_verbose_diagnostics=embedding_verbose_diagnostics,
                fence=fence,
            ),
            started_payload=started_payload,
            completed_payload=lambda embedded_result: {
                **started_payload,
                "embedding_count": len(embedded_result.chunks),
            },
            failed_message="RAG embedding failed.",
            failed_payload=started_payload,
        )

    async def _persist_chunks_mark_indexed_and_commit_observed(
        self,
        *,
        result: RagEmbeddedIndexingResult,
        recorder: PipelineStageRecorder,
        fence: RAGExecutionFence,
    ) -> None:
        """Write vectors and mark the document indexed in one observed commit."""

        stage = "vector_write"
        payload = {
            **_chunk_payload(result),
            "embedding_count": len(result.chunks),
            "vector_write_count": len(result.chunks),
            "upsert_count": len(result.chunks),
        }
        await run_observed_stage(
            recorder=recorder,
            stage=stage,
            started_message="RAG vector write started.",
            completed_message="RAG vector write completed.",
            operation=lambda: self._persist_chunks_mark_indexed_and_commit(
                result=result,
                fence=fence,
            ),
            started_payload=payload,
            completed_payload=payload,
            failed_message="RAG vector write failed.",
            failed_payload=payload,
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=DocumentPipelineDocumentMissing,
                    status="skipped",
                    message="RAG vector write skipped because the document is missing.",
                    payload=lambda _exc: {**payload, "missing_document": True},
                ),
                ObservedStageExceptionStatus(
                    exception_type=RAGIndexingSourceStaleError,
                    status="skipped",
                    message=(
                        "RAG vector write skipped because its OCR source is stale."
                    ),
                    payload=lambda _exc: {**payload, "stale_source": True},
                ),
            ),
        )

    async def _embed_chunks(
        self,
        result: RagIndexingResult,
        *,
        embedding_model: str,
        embedding_device: str,
        embedding_backend: EmbeddingBackend,
        embedding_batch_size: int,
        embedding_verbose_diagnostics: bool,
        fence: RAGExecutionFence,
    ) -> RagEmbeddedIndexingResult:
        """Attach embeddings without changing chunk ordering or metadata."""

        texts = [chunk.text for chunk in result.chunks]
        total = len(texts)
        async with self.session_factory() as checkpoint_session:
            stored_embeddings = await RAGCheckpointRepository(
                checkpoint_session,
                self.lease_policy,
            ).load_or_create_chunk_embeddings(result=result, fence=fence)
            await checkpoint_session.commit()

        embeddings: list[list[float] | None] = [
            stored_embeddings[chunk.chunk_id] for chunk in result.chunks
        ]
        completed = sum(embedding is not None for embedding in embeddings)
        await self._report_indexing_progress(
            completed=completed,
            total=total,
            fence=fence,
        )
        pending_indices = [
            index for index, embedding in enumerate(embeddings) if embedding is None
        ]
        for batch_start in range(0, len(pending_indices), embedding_batch_size):
            batch_indices = pending_indices[
                batch_start : batch_start + embedding_batch_size
            ]
            batch_texts = [texts[index] for index in batch_indices]
            batch_embeddings = await asyncio.to_thread(
                self.embedding_runtime.embed_texts,
                batch_texts,
                model_name=embedding_model,
                device=embedding_device,
                backend=embedding_backend,
                batch_size=embedding_batch_size,
                verbose_diagnostics=embedding_verbose_diagnostics,
            )
            checkpoint = {
                result.chunks[index].chunk_id: embedding
                for index, embedding in zip(
                    batch_indices,
                    batch_embeddings,
                    strict=True,
                )
            }
            async with self.session_factory() as checkpoint_session:
                await RAGCheckpointRepository(
                    checkpoint_session,
                    self.lease_policy,
                ).store_chunk_embeddings(
                    embeddings=checkpoint,
                    fence=fence,
                )
                await checkpoint_session.commit()
            for index, embedding in zip(
                batch_indices,
                batch_embeddings,
                strict=True,
            ):
                embeddings[index] = embedding
            completed += len(batch_embeddings)
            await self._report_indexing_progress(
                completed=completed,
                total=total,
                fence=fence,
            )
        if any(embedding is None for embedding in embeddings):
            raise RuntimeError("RAG embedding completed with missing chunk embeddings.")
        completed_embeddings = [
            embedding for embedding in embeddings if embedding is not None
        ]
        return result.with_embeddings(
            completed_embeddings,
            expected_dimensions=self.settings.pgvector_dimensions,
        )

    async def _report_indexing_progress(
        self,
        *,
        completed: int,
        total: int,
        fence: RAGExecutionFence,
    ) -> None:
        """Commit one user-visible embedding milestone independently."""

        progress = indexing_progress(completed=completed, total=total)
        try:
            async with self.session_factory() as progress_session:
                await RAGWorkRepository(
                    progress_session,
                    self.lease_policy,
                ).heartbeat(fence=fence)
                await DocumentPipelineStateService(
                    progress_session
                ).update_processing_progress(
                    document_id=fence.document_id,
                    progress=progress,
                )
                await progress_session.commit()
        except DocumentPipelineDocumentMissing:
            raise
        except RAGOwnershipLostError:
            raise
        except Exception:
            logger.warning(
                "Failed to persist RAG indexing progress milestone.",
                exc_info=True,
                extra={
                    "document_id": str(fence.document_id),
                    "completed": completed,
                    "total": total,
                },
            )

    async def _persist_chunks_mark_indexed_and_commit(
        self,
        *,
        result: RagEmbeddedIndexingResult,
        fence: RAGExecutionFence,
    ) -> None:
        """Commit the chunk replacement and indexed status atomically."""

        async with self.session_factory() as session:
            ownership = RAGWorkRepository(session, self.lease_policy)
            await ownership.heartbeat(fence=fence)
            await RAGRepository(session).store_rag_result(
                result=result,
            )
            await ownership.complete(fence=fence)
            await session.commit()

    async def _heartbeat(
        self,
        *,
        fence: RAGExecutionFence,
    ) -> None:
        async with self.session_factory() as session:
            await RAGWorkRepository(session, self.lease_policy).heartbeat(fence=fence)
            await session.commit()


def _chunk_payload(result: RagIndexingResult) -> dict[str, int]:
    return {
        "chunk_count": result.chunk_count,
        "oversized_chunk_count": result.oversized_chunk_count,
    }
