from __future__ import annotations

import asyncio
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
import logging
from time import perf_counter
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
)
from app.documents.repository import DocumentsRepository
from app.rag.embeddings import embed_texts
from app.rag.drafts import (
    RagChunkDraft,
    RagIndexingDraft,
    rag_indexing_draft_from_chunking_result,
)
from app.rag.observability import RagStageRecorder
from app.rag.repository import RAGRepository
from app.statement_index.service import StatementIndexService
from doc_processing.layout.bbox_index import OcrBlocksPayload
from doc_processing.retrieval.contracts import RAGChunkingConfig
from doc_processing.retrieval.rag_chunking import run_rag_chunking


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RAGIndexingInput:
    document_id: UUID
    markdown_text: str
    resolved_payload: dict[str, Any]
    ocr_blocks: OcrBlocksPayload
    source_pdf: bytes | None
    source_ocr_markdown_sha256: str | None
    source_ocr_blocks_sha256: str | None
    source_pdf_sha256: str | None


class RAGIndexingService:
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
    ) -> RagIndexingDraft:
        recorder = RagStageRecorder(
            self.session_factory,
            self.settings,
            document_id=document_id,
            logger=logger,
            logger_name=__name__,
        )
        indexing_input = await self._load_indexing_input_observed(
            document_id=document_id,
            recorder=recorder,
        )
        result = await self._build_rag_result_observed(
            indexing_input=indexing_input,
            config=config,
            recorder=recorder,
        )
        embeddings = await self._embed_chunks_observed(
            chunks=result.chunks,
            recorder=recorder,
        )
        await self._store_rag_result_observed(
            document_id=document_id,
            result=result,
            embeddings=embeddings,
            recorder=recorder,
        )
        return result

    async def _load_indexing_input_observed(
        self,
        *,
        document_id: UUID,
        recorder: RagStageRecorder,
    ) -> RAGIndexingInput:
        stage = "input_load"
        await recorder.record(
            stage=stage,
            status="started",
            message="RAG input load started.",
        )
        started_at = perf_counter()
        try:
            indexing_input = await self._load_indexing_input(document_id)
        except DocumentPipelineDocumentMissing:
            await recorder.record(
                stage=stage,
                status="skipped",
                message="RAG input load skipped because the document is missing.",
                duration_ms=_duration_ms(started_at),
                payload_json={"missing_document": True},
            )
            raise
        except Exception as exc:
            await recorder.record(
                stage=stage,
                status="failed",
                message="RAG input load failed.",
                level="error",
                duration_ms=_duration_ms(started_at),
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            raise

        await recorder.record(
            stage=stage,
            status="completed",
            message="RAG input load completed.",
            duration_ms=_duration_ms(started_at),
        )
        return indexing_input

    async def _build_rag_result_observed(
        self,
        *,
        indexing_input: RAGIndexingInput,
        config: RAGChunkingConfig,
        recorder: RagStageRecorder,
    ) -> RagIndexingDraft:
        stage = "chunking"
        await recorder.record(
            stage=stage,
            status="started",
            message="RAG chunking started.",
        )
        started_at = perf_counter()
        try:
            result = self._build_rag_result(indexing_input, config)
        except Exception as exc:
            await recorder.record(
                stage=stage,
                status="failed",
                message="RAG chunking failed.",
                level="error",
                duration_ms=_duration_ms(started_at),
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            raise

        await recorder.record(
            stage=stage,
            status="completed",
            message="RAG chunking completed.",
            duration_ms=_duration_ms(started_at),
            payload_json=_chunk_payload(result),
        )
        return result

    async def _embed_chunks_observed(
        self,
        *,
        chunks: Sequence[RagChunkDraft],
        recorder: RagStageRecorder,
    ) -> list[list[float]]:
        stage = "embedding"
        chunk_count = len(chunks)
        embedding_model = self.settings.embedding_model_name
        await recorder.record(
            stage=stage,
            status="started",
            message="RAG embedding started.",
            payload_json={
                "chunk_count": chunk_count,
                "embedding_model": embedding_model,
            },
        )
        started_at = perf_counter()
        try:
            embeddings = await self._embed_chunks(
                chunks,
                embedding_model=embedding_model,
            )
        except Exception as exc:
            await recorder.record(
                stage=stage,
                status="failed",
                message="RAG embedding failed.",
                level="error",
                duration_ms=_duration_ms(started_at),
                error_type=type(exc).__name__,
                error_message=str(exc),
                payload_json={
                    "chunk_count": chunk_count,
                    "embedding_model": embedding_model,
                },
            )
            raise

        await recorder.record(
            stage=stage,
            status="completed",
            message="RAG embedding completed.",
            duration_ms=_duration_ms(started_at),
            payload_json={
                "chunk_count": chunk_count,
                "embedding_count": len(embeddings),
                "embedding_model": embedding_model,
            },
        )
        return embeddings

    async def _store_rag_result_observed(
        self,
        *,
        document_id: UUID,
        result: RagIndexingDraft,
        embeddings: list[list[float]],
        recorder: RagStageRecorder,
    ) -> None:
        stage = "vector_write"
        payload = {
            **_chunk_payload(result),
            "embedding_count": len(embeddings),
            "vector_write_count": len(embeddings),
            "upsert_count": len(embeddings),
        }
        await recorder.record(
            stage=stage,
            status="started",
            message="RAG vector write started.",
            payload_json=payload,
        )
        started_at = perf_counter()
        try:
            await self._store_rag_result(
                document_id=document_id,
                result=result,
                embeddings=embeddings,
            )
        except DocumentPipelineDocumentMissing:
            await recorder.record(
                stage=stage,
                status="skipped",
                message="RAG vector write skipped because the document is missing.",
                duration_ms=_duration_ms(started_at),
                payload_json={**payload, "missing_document": True},
            )
            raise
        except Exception as exc:
            await recorder.record(
                stage=stage,
                status="failed",
                message="RAG vector write failed.",
                level="error",
                duration_ms=_duration_ms(started_at),
                error_type=type(exc).__name__,
                error_message=str(exc),
                payload_json=payload,
            )
            raise

        await recorder.record(
            stage=stage,
            status="completed",
            message="RAG vector write completed.",
            duration_ms=_duration_ms(started_at),
            payload_json=payload,
        )

    async def _load_indexing_input(self, document_id: UUID) -> RAGIndexingInput:
        async with self.session_factory() as session:
            document = await DocumentsRepository(session).get_for_rag_indexing(
                document_id
            )
            if document is None:
                raise DocumentPipelineDocumentMissing(
                    f"Document {document_id} was not found."
                )
            if document.artifact is None or not document.artifact.ocr_markdown:
                raise ValueError(
                    f"Document {document_id} does not have OCR markdown available."
                )
            resolved_payload = await StatementIndexService(
                session
            ).get_resolved_payload(document_id=document_id)
            if not resolved_payload["statements"]:
                raise ValueError(
                    f"Document {document_id} does not have resolved statements available."
                )
            if document.artifact.ocr_blocks_json is None:
                raise ValueError(
                    f"Document {document_id} does not have OCR blocks available."
                )

            return RAGIndexingInput(
                document_id=document_id,
                markdown_text=document.artifact.ocr_markdown,
                resolved_payload=deepcopy(resolved_payload),
                ocr_blocks=deepcopy(document.artifact.ocr_blocks_json),
                source_pdf=document.artifact.source_pdf,
                source_ocr_markdown_sha256=document.artifact.ocr_markdown_sha256,
                source_ocr_blocks_sha256=document.artifact.ocr_blocks_sha256,
                source_pdf_sha256=document.artifact.source_pdf_sha256,
            )

    def _build_rag_result(
        self,
        indexing_input: RAGIndexingInput,
        config: RAGChunkingConfig,
    ) -> RagIndexingDraft:
        return rag_indexing_draft_from_chunking_result(
            run_rag_chunking(
                document_id=str(indexing_input.document_id),
                markdown_text=indexing_input.markdown_text,
                resolved_payload=indexing_input.resolved_payload,
                ocr_blocks=indexing_input.ocr_blocks,
                source_pdf=indexing_input.source_pdf,
                source_ocr_markdown_sha256=indexing_input.source_ocr_markdown_sha256,
                source_ocr_blocks_sha256=indexing_input.source_ocr_blocks_sha256,
                source_pdf_sha256=indexing_input.source_pdf_sha256,
                config=config,
            )
        )

    async def _embed_chunks(
        self,
        chunks: Sequence[RagChunkDraft],
        *,
        embedding_model: str,
    ) -> list[list[float]]:
        texts = [chunk.text for chunk in chunks]
        return (
            await asyncio.to_thread(embed_texts, texts, model_name=embedding_model)
            if texts
            else []
        )

    async def _store_rag_result(
        self,
        *,
        document_id: UUID,
        result: RagIndexingDraft,
        embeddings: list[list[float]],
    ) -> None:
        async with self.session_factory() as session:
            await RAGRepository(session).store_rag_result(
                document_id=document_id,
                result=result,
                embeddings=embeddings,
            )
            await DocumentPipelineStateService(session).store_indexing_success(
                document_id
            )
            await session.commit()


def _duration_ms(started_at: float) -> int:
    return max(0, round((perf_counter() - started_at) * 1000))


def _chunk_payload(result: RagIndexingDraft) -> dict[str, int]:
    return {
        "chunk_count": result.chunk_count,
        "oversized_chunk_count": result.oversized_chunk_count,
    }
