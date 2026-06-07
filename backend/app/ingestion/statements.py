from __future__ import annotations

import logging
from time import perf_counter
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
    statement_extraction_progress,
)
from app.documents.repository import DocumentsRepository
from app.ingestion.extraction_cache import DocumentStatementExtractionCache
from app.ingestion.statement_observability import (
    StatementLlmUsageRecorder,
    statement_stage_recorder,
)
from app.observability.stage_recorder import PipelineStageRecorder
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.extraction.statement_pipeline import run_statement_pipeline_async
from doc_processing.layout.bbox_index import parse_glm_ocr_blocks_payload
from doc_processing.llm_io.litellm_client import bind_litellm_usage_observer


logger = logging.getLogger(__name__)


class StatementExtractionService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings or get_settings()

    async def run_statement_extraction(
        self,
        *,
        document_id: UUID,
        config: StatementPipelineConfig,
        extraction_payloads: list[dict] | None = None,
        force_refresh: bool = False,
    ) -> dict:
        stage_recorder = statement_stage_recorder(
            self.session_factory,
            self.settings,
            document_id=document_id,
            logger=logger,
            logger_name=__name__,
        )
        usage_recorder = StatementLlmUsageRecorder(
            self.session_factory,
            self.settings,
            document_id=document_id,
            logger=logger,
        )
        load_start = perf_counter()
        try:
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
                ocr_blocks = parse_glm_ocr_blocks_payload(
                    document.artifact.ocr_blocks_json
                )
                source_pdf = document.artifact.source_pdf
        except Exception as exc:
            await _record_failure(
                stage_recorder,
                stage="source_ocr",
                message="Statement extraction source OCR load failed.",
                exc=exc,
                duration_ms=_duration_ms(load_start),
            )
            raise
        await stage_recorder.record(
            stage="source_ocr",
            status="loaded",
            message="Statement extraction source OCR loaded.",
            duration_ms=_duration_ms(load_start),
            payload_json={
                "markdown_char_count": len(ocr_markdown),
                "page_count": len(ocr_blocks),
                "block_count": sum(len(page) for page in ocr_blocks),
                "source_pdf_byte_count": len(source_pdf) if source_pdf else None,
            },
        )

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
            await stage_recorder.record(
                stage="progress",
                status="updated",
                message="Statement extraction progress updated.",
                payload_json={"completed": completed, "total": total},
            )

        with bind_litellm_usage_observer(
            usage_recorder.record_llm_usage,
            operation="statement_extraction",
        ):
            result = await run_statement_pipeline_async(
                document_id=str(document_id),
                markdown_text=ocr_markdown,
                ocr_blocks=ocr_blocks,
                source_pdf=source_pdf,
                config=config,
                extraction_payloads=extraction_payloads,
                extraction_cache=DocumentStatementExtractionCache(
                    self.session_factory,
                    document_id=document_id,
                ),
                force_refresh=force_refresh,
                progress_callback=report_progress,
                observer=stage_recorder,
            )
        store_start = perf_counter()
        try:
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
                statement_count = len(
                    result["resolved_statements"].get("statements", [])
                )
        except Exception as exc:
            await _record_failure(
                stage_recorder,
                stage="resolved_statements",
                message="Statement extraction resolved statement storage failed.",
                exc=exc,
                duration_ms=_duration_ms(store_start),
            )
            raise
        await stage_recorder.record(
            stage="resolved_statements",
            status="stored",
            message="Statement extraction resolved statements stored.",
            duration_ms=_duration_ms(store_start),
            payload_json={"statement_count": statement_count},
        )
        return result


def _duration_ms(start: float) -> int:
    return max(0, round((perf_counter() - start) * 1000))


async def _record_failure(
    recorder: PipelineStageRecorder,
    *,
    stage: str,
    message: str,
    exc: BaseException,
    duration_ms: int | None = None,
    payload_json: dict | None = None,
    level: str = "error",
) -> None:
    await recorder.record(
        stage=stage,
        status="failed",
        message=message,
        level=level,
        duration_ms=duration_ms,
        error_type=type(exc).__name__,
        error_message=str(exc),
        payload_json=payload_json,
    )
