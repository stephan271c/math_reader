from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from uuid import UUID

from glmocr import GlmOcr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.db.sanitization import strip_nul_chars
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
)
from app.documents.alignment.service import AlignmentIndexService
from app.documents.alignment.sources import (
    AlignmentSourceInvariantError,
    AlignmentSourceOcrNotReadyError,
    AlignmentPageBuildSource,
)
from app.documents.repositories.documents import DocumentsRepository
from app.ingestion.ocr_observability import ocr_stage_recorder
from app.ingestion.runtime import OcrRuntimeManager
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import PipelineTaskOutcome
from app.observability.stage_recorder import (
    ObservedStageExceptionStatus,
    PipelineStageRecorder,
    run_observed_stage,
)
from doc_processing.layout.bbox_index import (
    OcrBlocksPayload,
    parse_glm_ocr_blocks_payload,
)
from doc_processing.selection.source_hashes import AlignmentSourceSnapshot

logger = logging.getLogger(__name__)


class OcrSourcePdfMissingError(ValueError):
    """Raised when OCR cannot start because the source PDF artifact is missing."""


@dataclass(frozen=True, slots=True)
class _OcrParseResult:
    markdown: str
    blocks: OcrBlocksPayload


class DocumentOcrService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings | None = None,
        runtime_manager: OcrRuntimeManager | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings or get_settings()
        self.runtime_manager = runtime_manager or OcrRuntimeManager(self.settings)

    async def process_document(
        self,
        document_id: UUID,
        *,
        correlation: CorrelationSnapshot | None = None,
    ) -> PipelineTaskOutcome:
        recorder = self._stage_recorder(document_id, correlation)
        try:
            source_pdf = await self._load_source_pdf_preflight(document_id, recorder)
            await self._ensure_runtime_observed(recorder)
            parse_result = await self._parse_document_observed(source_pdf, recorder)
            await self._store_ocr_success_observed(
                document_id=document_id,
                parse_result=parse_result,
                source_pdf=source_pdf,
                recorder=recorder,
            )
        except DocumentPipelineDocumentMissing:
            return PipelineTaskOutcome.SKIPPED
        except Exception:
            await self._mark_failed(document_id)
            raise
        return PipelineTaskOutcome.COMPLETED

    async def _load_source_pdf_preflight(
        self,
        document_id: UUID,
        recorder: PipelineStageRecorder,
    ) -> bytes:
        # Loading the source PDF is a pipeline precondition, not an OCR stage.
        # Only failures are recorded here; successful loads should not appear in
        # the user-visible stage timeline.
        try:
            return await self._load_source_pdf(document_id)
        except DocumentPipelineDocumentMissing:
            raise
        except OcrSourcePdfMissingError as exc:
            await recorder.record(
                stage="precondition",
                status="failed",
                message="OCR precondition failed.",
                level="error",
                error_type=type(exc).__name__,
                error_message=str(exc),
                payload_json={"reason": "missing_source_pdf"},
            )
            raise
        except Exception as exc:
            await recorder.record(
                stage="load_source_pdf",
                status="failed",
                message="OCR source PDF load failed.",
                level="error",
                error_type=type(exc).__name__,
                error_message=str(exc),
                payload_json={"stage": "load_source_pdf"},
            )
            raise

    def _stage_recorder(
        self,
        document_id: UUID,
        correlation: CorrelationSnapshot | None,
    ) -> PipelineStageRecorder:
        return ocr_stage_recorder(
            self.session_factory,
            self.settings,
            document_id=document_id,
            correlation=correlation,
            logger=logger,
            logger_name=__name__,
        )

    async def _ensure_runtime_observed(
        self,
        recorder: PipelineStageRecorder,
    ) -> None:
        stage = "runtime_ensure"
        payload = self._runtime_payload(verify_generation=True)
        await run_observed_stage(
            recorder=recorder,
            stage=stage,
            started_message="OCR runtime ensure started.",
            completed_status="ready",
            completed_message="OCR runtime ready.",
            operation=self.runtime_manager.ensure_runtime_async,
            started_payload=payload,
            completed_payload=payload,
            failed_message=f"OCR {stage} failed.",
            failed_payload={"stage": stage},
        )

    async def _parse_document_observed(
        self,
        source_pdf: bytes,
        recorder: PipelineStageRecorder,
    ) -> _OcrParseResult:
        stage = "parse"
        return await run_observed_stage(
            recorder=recorder,
            stage=stage,
            started_message="OCR parse started.",
            completed_status="succeeded",
            completed_message="OCR parse succeeded.",
            operation=lambda: asyncio.to_thread(
                self._run_ocr_with_tempfile,
                source_pdf,
            ),
            completed_payload=lambda result: _parse_summary_payload(
                result.markdown,
                result.blocks,
            ),
            failed_message=f"OCR {stage} failed.",
            failed_payload={"stage": stage},
        )

    async def _store_ocr_success_observed(
        self,
        *,
        document_id: UUID,
        parse_result: _OcrParseResult,
        source_pdf: bytes,
        recorder: PipelineStageRecorder,
    ) -> None:
        stage = "storage"
        parse_payload = _parse_summary_payload(
            parse_result.markdown,
            parse_result.blocks,
        )
        await run_observed_stage(
            recorder=recorder,
            stage=stage,
            started_message="OCR storage started.",
            completed_message="OCR storage completed.",
            operation=lambda: (
                self._store_ocr_success_and_build_or_replace_alignment_pages(
                    document_id,
                    parse_result.markdown,
                    parse_result.blocks,
                    source_pdf,
                    recorder,
                )
            ),
            started_payload=parse_payload,
            completed_payload=lambda alignment_pages_available: {
                **parse_payload,
                "alignment_pages_built_or_replaced": alignment_pages_available,
            },
            failed_message=f"OCR {stage} failed.",
            failed_payload={"stage": stage},
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=DocumentPipelineDocumentMissing,
                    status="skipped",
                    message="OCR storage skipped because the document is missing.",
                    payload={"missing_document": True},
                ),
            ),
        )

    async def _load_source_pdf(self, document_id: UUID) -> bytes:
        async with self.session_factory() as session:
            repository = DocumentsRepository(session)
            document = await repository.get_for_pdf_read(document_id)
            if document is None:
                raise DocumentPipelineDocumentMissing(
                    f"Document {document_id} was not found."
                )
            if document.artifact is None or document.artifact.source_pdf is None:
                raise OcrSourcePdfMissingError(
                    f"Document {document_id} does not have source PDF bytes."
                )
            return document.artifact.source_pdf

    def _run_ocr_with_tempfile(self, source_pdf: bytes) -> _OcrParseResult:
        with TemporaryDirectory(prefix="math-reader-ocr-") as temp_dir:
            input_pdf_path = Path(temp_dir) / "source.pdf"
            input_pdf_path.write_bytes(source_pdf)
            markdown, blocks = self._run_ocr(input_pdf_path)
            return _OcrParseResult(
                markdown=markdown,
                blocks=blocks,
            )

    def _run_ocr(self, input_pdf_path: Path) -> tuple[str, OcrBlocksPayload]:
        with GlmOcr(
            mode="selfhosted",
            model="glm-ocr",
            ocr_api_host=self.settings.ocr_api_host,
            ocr_api_port=self.settings.ocr_api_port,
            layout_device=self.settings.ocr_layout_device,
            enable_layout=self.settings.ocr_enable_layout,
        ) as parser:
            result = parser.parse(str(input_pdf_path), save_layout_visualization=False)

        markdown = result.markdown_result or ""
        markdown = strip_nul_chars(markdown)
        if not markdown.strip():
            raise ValueError("OCR markdown output was empty.")

        raw_blocks = strip_nul_chars(result.json_result)
        blocks = parse_glm_ocr_blocks_payload(raw_blocks)

        return markdown, blocks

    async def _store_ocr_success_and_build_or_replace_alignment_pages(
        self,
        document_id: UUID,
        markdown: str,
        blocks: OcrBlocksPayload,
        source_pdf: bytes,
        recorder: PipelineStageRecorder,
    ) -> bool:
        async with self.session_factory() as session:
            source = AlignmentSourceSnapshot(
                markdown_text=markdown,
                ocr_blocks=blocks,
                source_pdf=source_pdf,
            )
            await DocumentPipelineStateService(session).store_ocr_success(
                document_id=document_id,
                source=source,
            )
            alignment_pages_available = False
            alignment_start = perf_counter()
            await recorder.record(
                stage="alignment_build_or_replace",
                status="started",
                message="OCR alignment build-or-replace started.",
                session=session,
            )
            try:
                alignment_result = await AlignmentIndexService().build_or_replace_all_alignment_pages_from_source(
                    source=AlignmentPageBuildSource(
                        document_id=document_id,
                        source=source,
                    ),
                    session=session,
                    commit_on_success=False,
                )
                alignment_pages_available = alignment_result.has_pages
            except (
                AlignmentSourceInvariantError,
                AlignmentSourceOcrNotReadyError,
            ):
                raise
            except Exception as exc:
                logger.warning(
                    "Failed to build selection alignment for document %s; storing OCR without alignment.",
                    document_id,
                    exc_info=True,
                )
                await recorder.record(
                    stage="alignment_build_or_replace",
                    status="warning",
                    message=(
                        "OCR alignment build-or-replace failed; "
                        "storing OCR without alignment."
                    ),
                    level="warning",
                    duration_ms=_duration_ms(alignment_start),
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    payload_json={"alignment_pages_built_or_replaced": False},
                    session=session,
                )
            else:
                if alignment_pages_available:
                    await recorder.record(
                        stage="alignment_build_or_replace",
                        status="completed",
                        message="OCR alignment build-or-replace completed.",
                        duration_ms=_duration_ms(alignment_start),
                        payload_json={"alignment_pages_built_or_replaced": True},
                        session=session,
                    )
                else:
                    await recorder.record(
                        stage="alignment_build_or_replace",
                        status="warning",
                        message=(
                            "OCR alignment build-or-replace did not produce "
                            "alignment pages."
                        ),
                        level="warning",
                        duration_ms=_duration_ms(alignment_start),
                        payload_json={"alignment_pages_built_or_replaced": False},
                        session=session,
                    )
            await session.commit()
            return alignment_pages_available

    async def _mark_failed(self, document_id: UUID) -> None:
        async with self.session_factory() as session:
            try:
                await DocumentPipelineStateService(session).mark_ocr_failed(document_id)
            except DocumentPipelineDocumentMissing:
                return
            await session.commit()

    def _runtime_payload(self, *, verify_generation: bool) -> dict[str, Any]:
        return {
            "ocr_api_host": self.settings.ocr_api_host,
            "ocr_api_port": self.settings.ocr_api_port,
            "ocr_manage_container": self.settings.ocr_manage_container,
            "verify_generation": verify_generation,
        }


def _parse_summary_payload(
    markdown: str,
    blocks: OcrBlocksPayload,
) -> dict[str, int]:
    return {
        "markdown_char_count": len(markdown),
        "page_count": len(blocks),
        "block_count": sum(len(page) for page in blocks),
    }


def _duration_ms(start: float) -> int:
    return max(0, round((perf_counter() - start) * 1000))
