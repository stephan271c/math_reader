"""Run OCR and persist the source snapshot used by downstream alignment.

The OCR markdown, OCR block JSON, and source PDF bytes form the provenance
bundle reused to build selection alignment pages.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
from time import perf_counter
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import PipelineDiagnosticDetail, Settings
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineGenerationStaleError,
    DocumentPipelineStateService,
    OcrPublicationSourceStaleError,
)
from app.documents.alignment.service import AlignmentIndexService
from app.documents.alignment.sources import (
    AlignmentPageBuildSource,
)
from app.documents.enums import DocumentStatus
from app.documents.repositories.documents import DocumentsRepository
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.ingestion.ocr_providers.contracts import OcrParseResult, OcrProvider
from app.observability.contracts import CorrelationSnapshot
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.pipeline import PipelineTaskOutcome
from app.observability.stage_recorder import (
    PipelineStageRecorder,
    ObservedStageExceptionStatus,
    run_observed_stage,
)
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import build_pdf_line_index
from doc_processing.selection.alignment import AlignmentSourceUnsupportedError
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot

logger = logging.getLogger(__name__)


class OcrSourcePdfMissingError(ValueError):
    """Raised when OCR cannot start because the source PDF artifact is missing."""


@dataclass(frozen=True, slots=True)
class OcrSourcePdf:
    """Immutable original PDF bytes admitted for OCR."""

    payload: bytes


class DocumentOcrService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        provider: OcrProvider,
        settings: Settings,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.provider = provider

    async def process_document(
        self,
        document_id: UUID,
        *,
        expected_pipeline_generation_id: UUID | None = None,
        correlation: CorrelationSnapshot | None = None,
    ) -> PipelineTaskOutcome:
        recorder = self._stage_recorder(document_id, correlation)
        try:
            if expected_pipeline_generation_id is None:
                async with self.session_factory() as session:
                    document = await DocumentPipelineStateService(
                        session
                    )._get_document_or_raise(document_id)
                    expected_pipeline_generation_id = document.pipeline_generation_id
            assert expected_pipeline_generation_id is not None
            source_pdf = await self._load_source_pdf_preflight(
                document_id,
                expected_pipeline_generation_id,
                recorder,
            )
            await self._ensure_runtime_observed(recorder)
            parse_result = await self._parse_document_observed(
                source_pdf.payload,
                recorder,
            )
            await self._store_ocr_success_observed(
                document_id=document_id,
                expected_pipeline_generation_id=expected_pipeline_generation_id,
                parse_result=parse_result,
                source_pdf=source_pdf,
                recorder=recorder,
            )
        except DocumentPipelineDocumentMissing:
            return PipelineTaskOutcome.SKIPPED
        except DocumentPipelineGenerationStaleError:
            return PipelineTaskOutcome.SKIPPED
        except OcrPublicationSourceStaleError:
            return PipelineTaskOutcome.SKIPPED
        except Exception:
            if expected_pipeline_generation_id is not None:
                await self._mark_failed(
                    document_id,
                    expected_pipeline_generation_id,
                )
            raise
        return PipelineTaskOutcome.COMPLETED

    async def _load_source_pdf_preflight(
        self,
        document_id: UUID,
        expected_pipeline_generation_id: UUID,
        recorder: PipelineStageRecorder,
    ) -> OcrSourcePdf:
        # Loading the source PDF is a pipeline precondition, not an OCR stage.
        # Only failures are recorded here; successful loads should not appear in
        # the user-visible stage timeline.
        try:
            return await self._load_source_pdf(
                document_id, expected_pipeline_generation_id
            )
        except (
            DocumentPipelineDocumentMissing,
            DocumentPipelineGenerationStaleError,
        ):
            raise
        except OcrSourcePdfMissingError as exc:
            await recorder.record(
                stage="precondition",
                status="failed",
                message="OCR precondition failed.",
                level="error",
                error_type=type(exc).__name__,
                fields={"reason": "missing_source_pdf"},
            )
            raise
        except Exception as exc:
            await recorder.record(
                stage="load_source_pdf",
                status="failed",
                message="OCR source PDF load failed.",
                level="error",
                error_type=type(exc).__name__,
            )
            raise

    def _stage_recorder(
        self,
        document_id: UUID,
        correlation: CorrelationSnapshot | None,
    ) -> PipelineStageRecorder:
        detail = self.settings.pipeline_diagnostic_detail
        provider_fields = (
            {}
            if detail is PipelineDiagnosticDetail.OFF
            else self.provider.identity.diagnostic_fields()
        )
        return PipelineStageRecorder(
            DiagnosticRecorder(self.session_factory, self.settings),
            detail=detail,
            document_id=document_id,
            correlation=correlation
            or CorrelationSnapshot(
                document_id=document_id,
                pipeline_phase="ocr",
            ),
            pipeline_phase="ocr",
            event_name_prefix="document_pipeline.ocr",
            static_fields=provider_fields,
        )

    async def _ensure_runtime_observed(
        self,
        recorder: PipelineStageRecorder,
    ) -> None:
        if recorder.detail is PipelineDiagnosticDetail.OFF:
            await self.provider.ensure_ready(verify_generation=False)
            return
        stage = "runtime_ensure"
        fields = (
            self.provider.runtime_diagnostic_fields(verify_generation=False)
            if recorder.detail is PipelineDiagnosticDetail.VERBOSE
            else None
        )
        await run_observed_stage(
            recorder=recorder,
            stage=stage,
            started_message="OCR runtime ensure started.",
            completed_status="ready",
            completed_message="OCR runtime ready.",
            operation=lambda: self.provider.ensure_ready(verify_generation=False),
            started_fields=fields,
            completed_fields=fields,
            failed_message=f"OCR {stage} failed.",
        )

    async def _parse_document_observed(
        self,
        source_pdf: bytes,
        recorder: PipelineStageRecorder,
    ) -> OcrParseResult:
        stage = "parse"
        return await run_observed_stage(
            recorder=recorder,
            stage=stage,
            started_message="OCR parse started.",
            completed_status="succeeded",
            completed_message="OCR parse succeeded.",
            operation=lambda: self.provider.parse_pdf(source_pdf),
            completed_fields=lambda result: result.diagnostic_summary_fields(),
            failed_message=f"OCR {stage} failed.",
        )

    async def _store_ocr_success_observed(
        self,
        *,
        document_id: UUID,
        expected_pipeline_generation_id: UUID,
        parse_result: OcrParseResult,
        source_pdf: OcrSourcePdf,
        recorder: PipelineStageRecorder,
    ) -> None:
        if recorder.detail is PipelineDiagnosticDetail.OFF:
            await self._store_ocr_success_and_build_or_replace_alignment_pages(
                document_id,
                expected_pipeline_generation_id,
                parse_result.content,
                source_pdf,
                recorder,
            )
            return
        stage = "storage"
        await run_observed_stage(
            recorder=recorder,
            stage=stage,
            started_message="OCR storage started.",
            completed_message="OCR storage completed.",
            operation=lambda: (
                self._store_ocr_success_and_build_or_replace_alignment_pages(
                    document_id,
                    expected_pipeline_generation_id,
                    parse_result.content,
                    source_pdf,
                    recorder,
                )
            ),
            completed_fields=lambda alignment_pages_available: {
                "alignment_pages_built_or_replaced": alignment_pages_available,
            },
            failed_message=f"OCR {stage} failed.",
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=DocumentPipelineDocumentMissing,
                    status="skipped",
                    message="OCR storage skipped because the document is missing.",
                    fields={"missing_document": True},
                ),
                ObservedStageExceptionStatus(
                    exception_type=OcrPublicationSourceStaleError,
                    status="skipped",
                    message=("OCR storage skipped because its source PDF is stale."),
                    fields={"stale_source": True},
                ),
            ),
        )

    async def _load_source_pdf(
        self,
        document_id: UUID,
        expected_pipeline_generation_id: UUID,
    ) -> OcrSourcePdf:
        async with self.session_factory() as session:
            await DocumentPipelineStateService(session).require_current_generation(
                document_id=document_id,
                expected_pipeline_generation_id=expected_pipeline_generation_id,
            )
            repository = DocumentsRepository(session)
            document = await repository.get_for_ocr_pdf_read(document_id)
            if document is None:
                raise DocumentPipelineDocumentMissing(
                    f"Document {document_id} was not found."
                )
            if document.artifact is None or document.artifact.source_pdf is None:
                raise OcrSourcePdfMissingError(
                    f"Document {document_id} does not have source PDF bytes."
                )
            return OcrSourcePdf(
                payload=document.artifact.source_pdf,
            )

    async def _store_ocr_success_and_build_or_replace_alignment_pages(
        self,
        document_id: UUID,
        expected_pipeline_generation_id: UUID,
        content: CanonicalOcrContent,
        source_pdf: OcrSourcePdf,
        recorder: PipelineStageRecorder,
    ) -> bool:
        pdf_line_index = await asyncio.to_thread(
            build_pdf_line_index,
            source_pdf.payload,
        )
        alignment_observed = recorder.detail is not PipelineDiagnosticDetail.OFF
        alignment_start = 0.0
        async with self.session_factory() as session:
            source = AlignmentSourceSnapshot(
                pipeline_generation_id=expected_pipeline_generation_id,
                content=content,
                source_pdf=source_pdf.payload,
            )
            await DocumentPipelineStateService(session).store_ocr_success(
                document_id=document_id,
                expected_pipeline_generation_id=expected_pipeline_generation_id,
                source=source,
                pdf_line_index=pdf_line_index,
            )
            ocr_revision = await DocumentArtifactRepository(session).get_ocr_revision(
                document_id
            )
            if ocr_revision is None:
                raise OcrPublicationSourceStaleError(
                    f"OCR artifact for document {document_id} disappeared after "
                    "publication."
                )
            alignment_pages_available = False
            if alignment_observed:
                alignment_start = perf_counter()
                await recorder.record(
                    stage="alignment_build_or_replace",
                    status="started",
                    message="OCR alignment build-or-replace started.",
                    session=session,
                )
            try:
                await AlignmentIndexService().build_or_replace_all_alignment_pages_from_source(
                    source=AlignmentPageBuildSource(
                        document_id=document_id,
                        source=source,
                        pdf_line_index=pdf_line_index,
                        ocr_revision=ocr_revision,
                    ),
                    session=session,
                    commit_on_success=False,
                )
                alignment_pages_available = True
            except AlignmentSourceUnsupportedError as exc:
                if not alignment_observed:
                    logger.warning(
                        "Source does not support alignment for document %s; storing OCR without alignment.",
                        document_id,
                        exc_info=True,
                    )
                else:
                    await recorder.record(
                        stage="alignment_build_or_replace",
                        status="warning",
                        message=(
                            "OCR source does not support alignment; "
                            "storing OCR without alignment."
                        ),
                        level="warning",
                        duration_ms=_duration_ms(alignment_start),
                        error_type=type(exc).__name__,
                        fields={"alignment_pages_built_or_replaced": False},
                        session=session,
                        exception=exc,
                    )
            except Exception as exc:
                # End the canonical transaction before persisting the failure event,
                # otherwise the event would be rolled back with the OCR write.
                await session.rollback()
                if alignment_observed:
                    await recorder.record(
                        stage="alignment_build_or_replace",
                        status="failed",
                        message="OCR alignment build-or-replace failed.",
                        level="error",
                        duration_ms=_duration_ms(alignment_start),
                        error_type=type(exc).__name__,
                        fields={"alignment_pages_built_or_replaced": False},
                    )
                raise
            else:
                if alignment_observed:
                    await recorder.record(
                        stage="alignment_build_or_replace",
                        status="completed",
                        message="OCR alignment build-or-replace completed.",
                        duration_ms=_duration_ms(alignment_start),
                        fields={"alignment_pages_built_or_replaced": True},
                        session=session,
                    )
            await session.commit()
            return alignment_pages_available

    async def _mark_failed(
        self,
        document_id: UUID,
        expected_pipeline_generation_id: UUID,
    ) -> None:
        async with self.session_factory() as session:
            try:
                await DocumentPipelineStateService(session).update_status(
                    document_id,
                    DocumentStatus.failed,
                    expected_pipeline_generation_id=(expected_pipeline_generation_id),
                )
            except (
                DocumentPipelineDocumentMissing,
                DocumentPipelineGenerationStaleError,
            ):
                return
            await session.commit()


def _duration_ms(start: float) -> int:
    return max(0, round((perf_counter() - start) * 1000))
