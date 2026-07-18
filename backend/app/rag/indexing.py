"""Application service for building, embedding, and persisting RAG chunks.

Each stage is recorded separately so ingestion telemetry can distinguish input
load, chunking, embedding, and vector-write failures for one document.
"""

from __future__ import annotations

import asyncio
import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
)
from app.documents.enums import DocumentStatus
from app.documents.ocr_source import (
    PdfBackedOcrLayoutSource,
    build_pdf_backed_ocr_layout_source,
    load_document_ocr_source,
)
from app.observability.contracts import CorrelationSnapshot
from app.rag.embeddings import embed_texts
from app.rag.drafts import (
    RagEmbeddedIndexingDraft,
    RagIndexingDraft,
    RagSourceHashSnapshot,
    rag_indexing_draft_from_chunking_result,
)
from app.observability.stage_recorder import (
    ObservedStageExceptionStatus,
    PipelineStageRecorder,
    run_observed_stage,
)
from app.rag.observability import rag_stage_recorder
from app.rag.repository import RAGIndexingSourceStaleError, RAGRepository
from app.statement_index.service import StatementIndexService
from app.statement_index.schemas import StatementIndexRecord
from doc_processing.retrieval.contracts import RAGChunkingConfig
from doc_processing.retrieval.rag_chunking import run_rag_chunking


logger = logging.getLogger(__name__)


class RAGIndexingService:
    """Coordinates RAG indexing for a document using observed pipeline stages."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings or get_settings()

    async def run_rag_chunking(
        self,
        *,
        document_id: UUID,
        config: RAGChunkingConfig,
        correlation: CorrelationSnapshot | None = None,
    ) -> RagIndexingDraft:
        """Build and persist RAG chunks, returning the pre-embedding draft."""

        recorder = rag_stage_recorder(
            self.session_factory,
            self.settings,
            document_id=document_id,
            correlation=correlation,
            logger=logger,
            logger_name=__name__,
        )
        ocr_layout_source, statement_records = await self._load_indexing_input_observed(
            document_id=document_id,
            recorder=recorder,
        )
        result = await self._build_rag_result_observed(
            ocr_layout_source=ocr_layout_source,
            statement_records=statement_records,
            config=config,
            recorder=recorder,
        )
        embedded_result = await self._embed_chunks_observed(
            result=result,
            recorder=recorder,
        )
        await self._persist_chunks_mark_indexed_and_commit_observed(
            document_id=document_id,
            result=embedded_result,
            recorder=recorder,
        )
        return result

    async def _load_indexing_input_observed(
        self,
        *,
        document_id: UUID,
        recorder: PipelineStageRecorder,
    ) -> tuple[PdfBackedOcrLayoutSource, list[StatementIndexRecord]]:
        """Load OCR layout and statement index records as one observed stage."""

        async def load_indexing_input() -> tuple[
            PdfBackedOcrLayoutSource, list[StatementIndexRecord]
        ]:
            async with self.session_factory() as session:
                ocr_source = await load_document_ocr_source(
                    session,
                    document_id=document_id,
                )
                statement_records = await StatementIndexService(
                    session
                ).list_by_document(document_id=document_id)

            return build_pdf_backed_ocr_layout_source(ocr_source), statement_records

        return await run_observed_stage(
            recorder=recorder,
            stage="input_load",
            started_message="RAG input load started.",
            completed_message="RAG input load completed.",
            operation=load_indexing_input,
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
        statement_records: list[StatementIndexRecord],
        config: RAGChunkingConfig,
        recorder: PipelineStageRecorder,
    ) -> RagIndexingDraft:
        """Run deterministic chunking before embeddings are attached."""

        stage = "chunking"
        ocr_source = ocr_layout_source.ocr_source

        def build_rag_result() -> RagIndexingDraft:
            chunking_result = run_rag_chunking(
                document_id=str(ocr_source.document_id),
                markdown_text=ocr_source.ocr_markdown,
                statement_records=statement_records,
                layout_context=ocr_layout_source.layout_context,
                source_ocr_markdown_sha256=ocr_source.ocr_markdown_sha256,
                source_ocr_blocks_sha256=ocr_source.ocr_blocks_sha256,
                source_pdf_sha256=ocr_source.source_pdf_sha256,
                config=config,
            )
            return rag_indexing_draft_from_chunking_result(
                chunking_result,
                source_hashes=RagSourceHashSnapshot(
                    ocr_markdown_sha256=ocr_source.ocr_markdown_sha256,
                    ocr_blocks_sha256=ocr_source.ocr_blocks_sha256,
                    source_pdf_sha256=ocr_source.source_pdf_sha256,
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
        result: RagIndexingDraft,
        recorder: PipelineStageRecorder,
    ) -> RagEmbeddedIndexingDraft:
        """Embed every draft chunk with the configured embedding model."""

        stage = "embedding"
        chunk_count = len(result.chunks)
        embedding_model = self.settings.embedding_model_name
        started_payload = {
            "chunk_count": chunk_count,
            "embedding_model": embedding_model,
        }
        return await run_observed_stage(
            recorder=recorder,
            stage=stage,
            started_message="RAG embedding started.",
            completed_message="RAG embedding completed.",
            operation=lambda: self._embed_chunks(
                result,
                embedding_model=embedding_model,
            ),
            started_payload=started_payload,
            completed_payload=lambda embedded_result: {
                "chunk_count": chunk_count,
                "embedding_count": len(embedded_result.chunks),
                "embedding_model": embedding_model,
            },
            failed_message="RAG embedding failed.",
            failed_payload=started_payload,
        )

    async def _persist_chunks_mark_indexed_and_commit_observed(
        self,
        *,
        document_id: UUID,
        result: RagEmbeddedIndexingDraft,
        recorder: PipelineStageRecorder,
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
                document_id=document_id,
                result=result,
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
        result: RagIndexingDraft,
        *,
        embedding_model: str,
    ) -> RagEmbeddedIndexingDraft:
        """Attach embeddings without changing chunk ordering or metadata."""

        texts = [chunk.text for chunk in result.chunks]
        embeddings = (
            await asyncio.to_thread(embed_texts, texts, model_name=embedding_model)
            if texts
            else []
        )
        return result.with_embeddings(
            embeddings,
            expected_dimensions=self.settings.pgvector_dimensions,
        )

    async def _persist_chunks_mark_indexed_and_commit(
        self,
        *,
        document_id: UUID,
        result: RagEmbeddedIndexingDraft,
    ) -> None:
        """Commit the chunk replacement and indexed status atomically."""

        async with self.session_factory() as session:
            await RAGRepository(session).store_rag_result(
                document_id=document_id,
                result=result,
            )
            await DocumentPipelineStateService(session).update_status(
                document_id,
                DocumentStatus.indexed,
            )
            await session.commit()


def _chunk_payload(result: RagIndexingDraft) -> dict[str, int | None]:
    return {
        "chunk_count": result.chunk_count,
        "oversized_chunk_count": result.oversized_chunk_count,
    }
