from __future__ import annotations

import asyncio
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
import logging
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
)
from app.documents.repositories.artifacts import require_ocr_source_artifact
from app.documents.repositories.documents import DocumentsRepository
from app.observability.contracts import CorrelationSnapshot
from app.rag.embeddings import embed_texts
from app.rag.drafts import (
    RagChunkDraft,
    RagIndexingDraft,
    rag_indexing_draft_from_chunking_result,
)
from app.observability.stage_recorder import (
    ObservedStageExceptionStatus,
    PipelineStageRecorder,
    run_observed_stage,
)
from app.rag.observability import rag_stage_recorder
from app.rag.repository import RAGRepository
from app.statement_index.service import StatementIndexService
from doc_processing.layout.bbox_index import parse_glm_ocr_blocks_payload
from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    build_document_layout_context,
)
from doc_processing.retrieval.contracts import RAGChunkingConfig
from doc_processing.retrieval.rag_chunking import run_rag_chunking


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RAGIndexingInput:
    document_id: UUID
    markdown_text: str
    resolved_payload: dict[str, Any]
    layout_context: PdfBackedDocumentLayoutContext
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
        correlation: CorrelationSnapshot | None = None,
    ) -> RagIndexingDraft:
        recorder = rag_stage_recorder(
            self.session_factory,
            self.settings,
            document_id=document_id,
            correlation=correlation,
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
        recorder: PipelineStageRecorder,
    ) -> RAGIndexingInput:
        return await run_observed_stage(
            recorder=recorder,
            stage="input_load",
            started_message="RAG input load started.",
            completed_message="RAG input load completed.",
            operation=lambda: self._load_indexing_input(document_id),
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
        indexing_input: RAGIndexingInput,
        config: RAGChunkingConfig,
        recorder: PipelineStageRecorder,
    ) -> RagIndexingDraft:
        stage = "chunking"
        return await run_observed_stage(
            recorder=recorder,
            stage=stage,
            started_message="RAG chunking started.",
            completed_message="RAG chunking completed.",
            operation=lambda: self._build_rag_result(indexing_input, config),
            completed_payload=_chunk_payload,
            failed_message="RAG chunking failed.",
        )

    async def _embed_chunks_observed(
        self,
        *,
        chunks: Sequence[RagChunkDraft],
        recorder: PipelineStageRecorder,
    ) -> list[list[float]]:
        stage = "embedding"
        chunk_count = len(chunks)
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
                chunks,
                embedding_model=embedding_model,
            ),
            started_payload=started_payload,
            completed_payload=lambda embeddings: {
                "chunk_count": chunk_count,
                "embedding_count": len(embeddings),
                "embedding_model": embedding_model,
            },
            failed_message="RAG embedding failed.",
            failed_payload=started_payload,
        )

    async def _store_rag_result_observed(
        self,
        *,
        document_id: UUID,
        result: RagIndexingDraft,
        embeddings: list[list[float]],
        recorder: PipelineStageRecorder,
    ) -> None:
        stage = "vector_write"
        payload = {
            **_chunk_payload(result),
            "embedding_count": len(embeddings),
            "vector_write_count": len(embeddings),
            "upsert_count": len(embeddings),
        }
        await run_observed_stage(
            recorder=recorder,
            stage=stage,
            started_message="RAG vector write started.",
            completed_message="RAG vector write completed.",
            operation=lambda: self._store_rag_result(
                document_id=document_id,
                result=result,
                embeddings=embeddings,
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
            ),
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
            artifact = require_ocr_source_artifact(
                document.artifact,
                document_id=document_id,
            )
            resolved_payload = await StatementIndexService(
                session
            ).get_resolved_payload(document_id=document_id)
            if not resolved_payload["statements"]:
                raise ValueError(
                    f"Document {document_id} does not have resolved statements available."
                )
            resolved_payload = deepcopy(resolved_payload)

            source_pdf = artifact.source_pdf
            assert isinstance(source_pdf, bytes)
            ocr_markdown = artifact.ocr_markdown
            assert isinstance(ocr_markdown, str)
            ocr_blocks_json = deepcopy(artifact.ocr_blocks_json)
            source_ocr_markdown_sha256 = artifact.ocr_markdown_sha256
            source_ocr_blocks_sha256 = artifact.ocr_blocks_sha256
            source_pdf_sha256 = artifact.source_pdf_sha256

        ocr_blocks = parse_glm_ocr_blocks_payload(ocr_blocks_json)
        return RAGIndexingInput(
            document_id=document_id,
            markdown_text=ocr_markdown,
            resolved_payload=resolved_payload,
            layout_context=build_document_layout_context(
                document_id=str(document_id),
                markdown_text=ocr_markdown,
                ocr_blocks=ocr_blocks,
                source_pdf=source_pdf,
            ),
            source_ocr_markdown_sha256=source_ocr_markdown_sha256,
            source_ocr_blocks_sha256=source_ocr_blocks_sha256,
            source_pdf_sha256=source_pdf_sha256,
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
                layout_context=indexing_input.layout_context,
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


def _chunk_payload(result: RagIndexingDraft) -> dict[str, int | None]:
    return {
        "chunk_count": result.chunk_count,
        "oversized_chunk_count": result.oversized_chunk_count,
    }
