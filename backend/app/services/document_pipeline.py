from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models.enums import DocumentStatus
from app.repositories.documents import DocumentsRepository
from doc_processing.document_pipeline.contracts import RAGChunkingConfig, StatementPipelineConfig
from doc_processing.document_pipeline.rag_chunking import run_rag_chunking
from doc_processing.document_pipeline.statement_pipeline import run_statement_pipeline_async


class DocumentPipelineService:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def run_statement_pipeline(
        self,
        *,
        document_id: UUID,
        config: StatementPipelineConfig,
        extraction_payloads: list[dict] | None = None,
    ) -> dict:
        async with self.session_factory() as session:
            repository = DocumentsRepository(session)
            document = await repository.get(document_id)
            if document is None:
                raise ValueError(f"Document {document_id} was not found.")
            if document.artifact is None or not document.artifact.ocr_markdown:
                raise ValueError(f"Document {document_id} does not have OCR markdown available.")
            if document.artifact.ocr_blocks_json is None:
                raise ValueError(f"Document {document_id} does not have OCR blocks available.")

            result = await run_statement_pipeline_async(
                document_id=str(document_id),
                markdown_text=document.artifact.ocr_markdown,
                ocr_blocks=document.artifact.ocr_blocks_json,
                source_pdf=document.artifact.source_pdf,
                config=config,
                extraction_payloads=extraction_payloads,
            )
            await repository.store_statement_pipeline_result(
                document_id=document_id,
                resolved_statements_json=result["resolved_statements"],
                statement_highlights_json=result["statement_highlights"],
                status=DocumentStatus.chunks_pending,
            )
            await session.commit()
            return result

    async def run_rag_chunking(
        self,
        *,
        document_id: UUID,
        config: RAGChunkingConfig,
    ) -> dict:
        async with self.session_factory() as session:
            repository = DocumentsRepository(session)
            document = await repository.get(document_id)
            if document is None:
                raise ValueError(f"Document {document_id} was not found.")
            if document.artifact is None or not document.artifact.ocr_markdown:
                raise ValueError(f"Document {document_id} does not have OCR markdown available.")
            if document.artifact.resolved_statements_json is None:
                raise ValueError(f"Document {document_id} does not have resolved statements available.")
            if document.artifact.ocr_blocks_json is None:
                raise ValueError(f"Document {document_id} does not have OCR blocks available.")

            result = run_rag_chunking(
                document_id=str(document_id),
                markdown_text=document.artifact.ocr_markdown,
                resolved_payload=document.artifact.resolved_statements_json,
                ocr_blocks=document.artifact.ocr_blocks_json,
                source_pdf=document.artifact.source_pdf,
                config=config,
            )
            await repository.store_rag_result(
                document_id=document_id,
                rag_manifest_json=result["rag_manifest"],
                chunks=result["chunks"],
                status=DocumentStatus.indexed,
            )
            await session.commit()
            return result
