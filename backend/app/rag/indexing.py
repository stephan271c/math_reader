from __future__ import annotations

import asyncio
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.documents.enums import DocumentStatus
from app.rag.embeddings import embed_texts
from app.rag.repository import RAGRepository
from app.documents.repository import DocumentsRepository
from app.statement_index.service import StatementIndexService
from doc_processing.retrieval.contracts import RAGChunkingConfig
from doc_processing.retrieval.rag_chunking import run_rag_chunking


class RAGIndexingService:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def run_rag_chunking(
        self,
        *,
        document_id: UUID,
        config: RAGChunkingConfig,
    ) -> dict:
        async with self.session_factory() as session:
            document = await DocumentsRepository(session).get(document_id)
            if document is None:
                raise ValueError(f"Document {document_id} was not found.")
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

            result = run_rag_chunking(
                document_id=str(document_id),
                markdown_text=document.artifact.ocr_markdown,
                resolved_payload=resolved_payload,
                ocr_blocks=document.artifact.ocr_blocks_json,
                source_pdf=document.artifact.source_pdf,
                source_ocr_markdown_sha256=document.artifact.ocr_markdown_sha256,
                source_ocr_blocks_sha256=document.artifact.ocr_blocks_sha256,
                source_pdf_sha256=document.artifact.source_pdf_sha256,
                config=config,
            )
            texts = [str(chunk["text"]) for chunk in result["chunks"]]
            embeddings = await asyncio.to_thread(embed_texts, texts) if texts else []
            await RAGRepository(session).store_rag_result(
                document_id=document_id,
                rag_manifest_json=result["rag_manifest"],
                chunks=result["chunks"],
                embeddings=embeddings,
                status=DocumentStatus.indexed,
            )
            await session.commit()
            return result
