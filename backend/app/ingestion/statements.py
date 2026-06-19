from __future__ import annotations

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
    statement_extraction_progress,
)
from app.documents.repositories.artifacts import require_ocr_source_artifact
from app.documents.repositories.documents import DocumentsRepository
from app.ingestion.extraction_cache import DocumentStatementExtractionCache
from app.ingestion.statement_observability import (
    StatementLlmUsageRecorder,
    statement_pipeline_observer,
    statement_stage_recorder,
)
from app.observability.contracts import CorrelationSnapshot
from app.observability.stage_recorder import run_observed_stage
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.extraction.statement_pipeline import run_statement_pipeline_async
from doc_processing.layout.bbox_index import (
    OcrBlocksPayload,
    parse_glm_ocr_blocks_payload,
)
from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    build_document_layout_context,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _SourceOcrLoadResult:
    ocr_markdown: str
    ocr_blocks: OcrBlocksPayload
    source_pdf: bytes
    layout_context: PdfBackedDocumentLayoutContext


@dataclass(frozen=True, slots=True)
class _ResolvedStatementStoreResult:
    result: dict[str, Any]
    statement_count: int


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
        correlation: CorrelationSnapshot | None = None,
    ) -> dict:
        stage_recorder = statement_stage_recorder(
            self.session_factory,
            self.settings,
            document_id=document_id,
            correlation=correlation,
            logger=logger,
            logger_name=__name__,
        )
        usage_recorder = StatementLlmUsageRecorder(
            self.session_factory,
            self.settings,
            document_id=document_id,
            operation="statement_extraction",
            correlation=correlation,
            logger=logger,
        )
        source_ocr = await run_observed_stage(
            recorder=stage_recorder,
            stage="source_ocr",
            started_message="Statement extraction source OCR load started.",
            completed_status="loaded",
            completed_message="Statement extraction source OCR loaded.",
            operation=lambda: self._load_source_ocr(document_id),
            completed_payload=_source_ocr_loaded_payload,
            failed_message="Statement extraction source OCR load failed.",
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

        result = await run_statement_pipeline_async(
            document_id=str(document_id),
            markdown_text=source_ocr.ocr_markdown,
            ocr_blocks=source_ocr.ocr_blocks,
            layout_context=source_ocr.layout_context,
            config=config,
            extraction_payloads=extraction_payloads,
            extraction_cache=DocumentStatementExtractionCache(
                self.session_factory,
                document_id=document_id,
            ),
            force_refresh=force_refresh,
            progress_callback=report_progress,
            observer=statement_pipeline_observer(stage_recorder),
            usage_observer=usage_recorder,
        )
        stored = await run_observed_stage(
            recorder=stage_recorder,
            stage="resolved_statements",
            started_message="Statement extraction resolved statement storage started.",
            completed_status="stored",
            completed_message="Statement extraction resolved statements stored.",
            operation=lambda: self._store_resolved_statements(
                document_id=document_id,
                result=result,
                ocr_markdown=source_ocr.ocr_markdown,
            ),
            completed_payload=lambda value: {"statement_count": value.statement_count},
            failed_message="Statement extraction resolved statement storage failed.",
        )
        return stored.result

    async def _load_source_ocr(self, document_id: UUID) -> _SourceOcrLoadResult:
        async with self.session_factory() as session:
            repository = DocumentsRepository(session)
            document = await repository.get(document_id)
            if document is None:
                raise DocumentPipelineDocumentMissing(
                    f"Document {document_id} was not found."
                )
            artifact = require_ocr_source_artifact(
                document.artifact,
                document_id=document_id,
            )
            source_pdf = artifact.source_pdf
            assert isinstance(source_pdf, bytes)
            ocr_markdown = artifact.ocr_markdown
            assert isinstance(ocr_markdown, str)
            ocr_blocks_json = deepcopy(artifact.ocr_blocks_json)

        ocr_blocks = parse_glm_ocr_blocks_payload(ocr_blocks_json)
        return _SourceOcrLoadResult(
            ocr_markdown=ocr_markdown,
            ocr_blocks=ocr_blocks,
            source_pdf=source_pdf,
            layout_context=build_document_layout_context(
                document_id=str(document_id),
                markdown_text=ocr_markdown,
                ocr_blocks=ocr_blocks,
                source_pdf=source_pdf,
            ),
        )

    async def _store_resolved_statements(
        self,
        *,
        document_id: UUID,
        result: dict[str, Any],
        ocr_markdown: str,
    ) -> _ResolvedStatementStoreResult:
        async with self.session_factory() as session:
            updated_result = dict(result)
            app_resolved_statements = AppResolvedStatements.from_pipeline_payload(
                updated_result["resolved_statements"]
            )
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=app_resolved_statements,
                ocr_markdown=ocr_markdown,
            )
            updated_result["resolved_statements"] = app_resolved_statements.as_dict()
            await session.commit()
            statement_count = len(
                updated_result["resolved_statements"].get("statements", [])
            )
            return _ResolvedStatementStoreResult(
                result=updated_result,
                statement_count=statement_count,
            )


def _source_ocr_loaded_payload(
    source_ocr: _SourceOcrLoadResult,
) -> dict[str, int | None]:
    return {
        "markdown_char_count": len(source_ocr.ocr_markdown),
        "page_count": len(source_ocr.ocr_blocks),
        "block_count": sum(len(page) for page in source_ocr.ocr_blocks),
        "source_pdf_byte_count": len(source_ocr.source_pdf),
    }
