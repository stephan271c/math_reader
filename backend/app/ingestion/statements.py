from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
    statement_extraction_progress,
)
from app.documents.repository import DocumentsRepository
from app.ingestion.extraction_cache import DocumentStatementExtractionCache
from app.statement_index.sanitization import AppResolvedStatements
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
        force_refresh: bool = False,
    ) -> dict:
        async with self.session_factory() as session:
            repository = DocumentsRepository(session)
            document = await repository.get(document_id)
            if document is None:
                raise DocumentPipelineDocumentMissing(
                    f"Document {document_id} was not found."
                )
            if document.artifact is None or not document.artifact.ocr_markdown:
                raise ValueError(
                    f"Document {document_id} does not have OCR markdown available."
                )
            if document.artifact.ocr_blocks_json is None:
                raise ValueError(
                    f"Document {document_id} does not have OCR blocks available."
                )
            ocr_markdown = document.artifact.ocr_markdown
            ocr_blocks_json = document.artifact.ocr_blocks_json
            source_pdf = document.artifact.source_pdf

        async def report_progress(completed: int, total: int) -> None:
            async with self.session_factory() as progress_session:
                await DocumentPipelineStateService(
                    progress_session
                ).update_statement_progress(
                    document_id=document_id,
                    progress=statement_extraction_progress(
                        completed=completed,
                        total=total,
                    ),
                )
                await progress_session.commit()

        result = await run_statement_pipeline_async(
            document_id=str(document_id),
            markdown_text=ocr_markdown,
            ocr_blocks=ocr_blocks_json,
            source_pdf=source_pdf,
            config=config,
            extraction_payloads=extraction_payloads,
            extraction_cache=DocumentStatementExtractionCache(
                self.session_factory,
                document_id=document_id,
            ),
            force_refresh=force_refresh,
            progress_callback=report_progress,
        )
        async with self.session_factory() as session:
            result = dict(result)
            app_resolved_statements = AppResolvedStatements.from_pipeline_payload(
                result["resolved_statements"]
            )
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=app_resolved_statements,
            )
            result["resolved_statements"] = app_resolved_statements.as_dict()
            await session.commit()
            return result
