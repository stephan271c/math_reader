"""Safe, document-correlated stage telemetry for arXiv acquisition."""

from __future__ import annotations

from collections.abc import Mapping
import logging
from typing import Any, Protocol
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.contracts import CorrelationSnapshot
from app.observability.stage_recorder import PipelineStageRecorder, StageRecorderConfig
from doc_processing.arxiv import ArxivSourceFetch


logger = logging.getLogger(__name__)

ARXIV_IMPORT_STAGE_RECORDER = StageRecorderConfig(
    pipeline_phase="arxiv_import",
    event_type_prefix="document_pipeline.arxiv_import",
    stage_log_extra_key="arxiv_stage",
    include_duration_and_error_in_payload=True,
)


class ArxivAcquisitionObserver(Protocol):
    async def record(
        self,
        *,
        stage: str,
        status: str,
        message: str,
        level: str = "info",
        duration_ms: int | None = None,
        error_type: str | None = None,
        payload_json: Mapping[str, Any] | None = None,
    ) -> None: ...


async def observe_arxiv_acquisition_best_effort(
    observer: ArxivAcquisitionObserver | None, **event: Any
) -> None:
    if observer is None:
        return
    try:
        await observer.record(**event)
    except Exception:
        logger.warning("Failed to record arXiv acquisition telemetry.", exc_info=True)


class ArxivAcquisitionTelemetryAdapter:
    """Restrict acquisition telemetry to stage identity and allow-listed facts."""

    def __init__(self, recorder: PipelineStageRecorder) -> None:
        self.recorder = recorder

    async def record(
        self,
        *,
        stage: str,
        status: str,
        message: str,
        level: str = "info",
        duration_ms: int | None = None,
        error_type: str | None = None,
        payload_json: Mapping[str, Any] | None = None,
    ) -> None:
        await self.recorder.record(
            stage=stage,
            status=status,
            message=message,
            level=level,
            duration_ms=duration_ms,
            error_type=error_type,
            # Remote exception strings and submitted references are never sent.
            error_message=None,
            payload_json=dict(payload_json or {}),
        )


def arxiv_import_stage_recorder(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    *,
    document_id: UUID,
    project_id: UUID,
    request_id: str | None,
) -> PipelineStageRecorder:
    return PipelineStageRecorder(
        session_factory,
        settings,
        document_id=document_id,
        correlation=CorrelationSnapshot(
            request_id=request_id,
            document_id=document_id,
            project_id=project_id,
            pipeline_phase=ARXIV_IMPORT_STAGE_RECORDER.pipeline_phase,
        ),
        logger=logger,
        logger_name=__name__,
        config=ARXIV_IMPORT_STAGE_RECORDER,
    )


def pdf_download_payload(
    *,
    byte_count: int,
    sha256: str,
) -> dict[str, object]:
    return {
        "remote_pdf_byte_count": byte_count,
        "remote_pdf_sha256": sha256,
    }


def source_fetch_payload(source: ArxivSourceFetch) -> dict[str, object]:
    payload: dict[str, object] = {"tex_source_status": source.status.value}
    if source.size_bytes is not None:
        payload["tex_source_byte_count"] = source.size_bytes
    if source.sha256 is not None:
        payload["tex_source_sha256"] = source.sha256
    if source.magic_type is not None:
        payload["tex_source_magic_type"] = source.magic_type.value
    return payload


__all__ = [
    "ArxivAcquisitionObserver",
    "ArxivAcquisitionTelemetryAdapter",
    "arxiv_import_stage_recorder",
    "observe_arxiv_acquisition_best_effort",
    "pdf_download_payload",
    "source_fetch_payload",
]
