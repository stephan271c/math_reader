from __future__ import annotations

import asyncio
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
from app.documents.alignment import AlignmentIndexService, AlignmentRebuildResult
from app.documents.alignment_read_source import (
    AlignmentReadSourceInvariantError,
    AlignmentReadSourceOcrNotReadyError,
    AlignmentRebuildSource,
)
from app.documents.repository import DocumentsRepository
from app.ingestion.ocr_observability import ocr_stage_recorder
from app.ingestion.runtime import OcrRuntimeManager
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import PipelineTaskOutcome
from app.observability.stage_recorder import PipelineStageRecorder
from doc_processing.layout.bbox_index import (
    OcrBlocksPayload,
    parse_glm_ocr_blocks_payload,
)
from doc_processing.selection.source_hashes import AlignmentSourceSnapshot

logger = logging.getLogger(__name__)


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
        recorder = ocr_stage_recorder(
            self.session_factory,
            self.settings,
            document_id=document_id,
            correlation=correlation,
            logger=logger,
            logger_name=__name__,
        )
        current_stage = "load_source_pdf"
        stage_start = perf_counter()
        try:
            source_pdf = await self._load_source_pdf(document_id)

            current_stage = "runtime_ensure"
            stage_start = perf_counter()
            await recorder.record(
                stage=current_stage,
                status="started",
                message="OCR runtime ensure started.",
                payload_json=self._runtime_payload(verify_generation=True),
            )
            await self.runtime_manager.ensure_runtime_async()

            await recorder.record(
                stage=current_stage,
                status="ready",
                message="OCR runtime ready.",
                duration_ms=_duration_ms(stage_start),
                payload_json=self._runtime_payload(verify_generation=True),
            )

            current_stage = "parse"
            stage_start = perf_counter()
            await recorder.record(
                stage=current_stage,
                status="started",
                message="OCR parse started.",
            )
            markdown, blocks = await asyncio.to_thread(
                self._run_ocr_with_tempfile, source_pdf
            )
            parse_payload = _parse_summary_payload(markdown, blocks)
            await recorder.record(
                stage=current_stage,
                status="succeeded",
                message="OCR parse succeeded.",
                duration_ms=_duration_ms(stage_start),
                payload_json=parse_payload,
            )

            current_stage = "storage"
            stage_start = perf_counter()
            await recorder.record(
                stage=current_stage,
                status="started",
                message="OCR storage started.",
                payload_json=parse_payload,
            )
            alignment_rebuilt = await self._store_success(
                document_id, markdown, blocks, source_pdf, recorder
            )
            await recorder.record(
                stage=current_stage,
                status="completed",
                message="OCR storage completed.",
                duration_ms=_duration_ms(stage_start),
                payload_json={
                    **parse_payload,
                    "alignment_rebuilt": alignment_rebuilt,
                },
            )
        except DocumentPipelineDocumentMissing:
            return PipelineTaskOutcome.SKIPPED
        except Exception as exc:
            await recorder.record(
                stage=current_stage,
                status="failed",
                message=f"OCR {current_stage} failed.",
                level="error",
                duration_ms=_duration_ms(stage_start),
                error_type=type(exc).__name__,
                error_message=str(exc),
                payload_json={"stage": current_stage},
            )
            await self._mark_failed(document_id)
            raise
        return PipelineTaskOutcome.COMPLETED

    async def _load_source_pdf(self, document_id: UUID) -> bytes:
        async with self.session_factory() as session:
            repository = DocumentsRepository(session)
            document = await repository.get_for_pdf_read(document_id)
            if document is None:
                raise DocumentPipelineDocumentMissing(
                    f"Document {document_id} was not found."
                )
            if document.artifact is None or document.artifact.source_pdf is None:
                raise ValueError(
                    f"Document {document_id} does not have source PDF bytes."
                )
            return document.artifact.source_pdf

    def _run_ocr_with_tempfile(self, source_pdf: bytes) -> tuple[str, OcrBlocksPayload]:
        with TemporaryDirectory(prefix="math-reader-ocr-") as temp_dir:
            input_pdf_path = Path(temp_dir) / "source.pdf"
            input_pdf_path.write_bytes(source_pdf)
            return self._run_ocr(input_pdf_path)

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

    async def _store_success(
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
            alignment_rebuilt = False
            alignment_start = perf_counter()
            await recorder.record(
                stage="alignment_rebuild",
                status="started",
                message="OCR alignment rebuild started.",
                session=session,
            )
            try:
                alignment_result = await AlignmentIndexService().rebuild_all_alignment_pages_from_source(
                    source=AlignmentRebuildSource(
                        document_id=document_id,
                        source=source,
                    ),
                    session=session,
                    commit_on_rebuild=False,
                )
                alignment_rebuilt = bool(alignment_result)
            except (
                AlignmentReadSourceInvariantError,
                AlignmentReadSourceOcrNotReadyError,
            ):
                raise
            except Exception as exc:
                logger.warning(
                    "Failed to build selection alignment for document %s; storing OCR without alignment.",
                    document_id,
                    exc_info=True,
                )
                await recorder.record(
                    stage="alignment_rebuild",
                    status="warning",
                    message="OCR alignment rebuild failed; storing OCR without alignment.",
                    level="warning",
                    duration_ms=_duration_ms(alignment_start),
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    payload_json={"alignment_rebuilt": False},
                    session=session,
                )
            else:
                if alignment_rebuilt:
                    await recorder.record(
                        stage="alignment_rebuild",
                        status="completed",
                        message="OCR alignment rebuild completed.",
                        duration_ms=_duration_ms(alignment_start),
                        payload_json={"alignment_rebuilt": True},
                        session=session,
                    )
                else:
                    error_type = _alignment_error_type(alignment_result)
                    error_message = _alignment_error_message(alignment_result)
                    await recorder.record(
                        stage="alignment_rebuild",
                        status="warning",
                        message=(
                            "OCR alignment rebuild failed; storing OCR without alignment."
                            if error_type
                            else "OCR alignment rebuild did not produce alignment pages."
                        ),
                        level="warning",
                        duration_ms=_duration_ms(alignment_start),
                        error_type=error_type,
                        error_message=error_message,
                        payload_json={"alignment_rebuilt": False},
                        session=session,
                    )
            await session.commit()
            return alignment_rebuilt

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


def _alignment_error_type(result: object) -> str | None:
    if isinstance(result, AlignmentRebuildResult):
        return result.error_type
    return None


def _alignment_error_message(result: object) -> str | None:
    if isinstance(result, AlignmentRebuildResult):
        return result.error_message
    return None
