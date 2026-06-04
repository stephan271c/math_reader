from __future__ import annotations

import asyncio
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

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
from app.rag.repository import RAGRepository
from app.statement_index.service import StatementIndexService
from doc_processing.retrieval.contracts import RAGChunkingConfig
from doc_processing.retrieval.rag_chunking import run_rag_chunking


@dataclass(frozen=True, slots=True)
class RAGIndexingInput:
    document_id: UUID
    markdown_text: str
    resolved_payload: dict[str, Any]
    ocr_blocks: dict[str, Any] | list[Any]
    source_pdf: bytes | None
    source_ocr_markdown_sha256: str | None
    source_ocr_blocks_sha256: str | None
    source_pdf_sha256: str | None


class RAGIndexingService:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def run_rag_chunking(
        self,
        *,
        document_id: UUID,
        config: RAGChunkingConfig,
    ) -> RagIndexingDraft:
        indexing_input = await self._load_indexing_input(document_id)
        result = self._build_rag_result(indexing_input, config)
        embeddings = await self._embed_chunks(result.chunks)
        await self._store_rag_result(
            document_id=document_id,
            result=result,
            embeddings=embeddings,
        )
        return result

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

    async def _embed_chunks(self, chunks: Sequence[RagChunkDraft]) -> list[list[float]]:
        texts = [chunk.text for chunk in chunks]
        return await asyncio.to_thread(embed_texts, texts) if texts else []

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
                rag_manifest_json=result.rag_manifest,
                chunks=result.chunks,
                embeddings=embeddings,
            )
            await DocumentPipelineStateService(session).store_indexing_success(
                document_id
            )
            await session.commit()
