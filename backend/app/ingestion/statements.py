from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.documents.enums import DocumentStatus
from app.documents.repository import DocumentsRepository
from app.statement_index.sanitization import sanitize_resolved_statements_for_app
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.extraction.statement_pipeline import run_statement_pipeline_async


class StatementExtractionService:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def run_statement_extraction(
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
                raise ValueError(
                    f"Document {document_id} does not have OCR markdown available."
                )
            if document.artifact.ocr_blocks_json is None:
                raise ValueError(
                    f"Document {document_id} does not have OCR blocks available."
                )

            result = await run_statement_pipeline_async(
                document_id=str(document_id),
                markdown_text=document.artifact.ocr_markdown,
                ocr_blocks=document.artifact.ocr_blocks_json,
                source_pdf=document.artifact.source_pdf,
                config=config,
                extraction_payloads=extraction_payloads,
            )
            result = dict(result)
            result["resolved_statements"] = sanitize_resolved_statements_for_app(
                result["resolved_statements"]
            )
            await repository.store_statement_pipeline_result(
                document_id=document_id,
                resolved_statements_json=result["resolved_statements"],
                status=DocumentStatus.chunks_pending,
            )
            await session.commit()
            return result
