"""Safe, document-correlated diagnostics for arXiv acquisition."""

from __future__ import annotations

import logging
from typing import Protocol

from app.observability.contracts import (
    CorrelationSnapshot,
    DiagnosticEvent,
    DiagnosticFields,
    JsonValue,
)
from app.observability.diagnostics import DiagnosticRecorder
from doc_processing.arxiv import ArxivSourceFetch


logger = logging.getLogger(__name__)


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
        fields: DiagnosticFields | None = None,
        exception: BaseException | None = None,
    ) -> None: ...


async def observe_arxiv_acquisition_best_effort(
    observer: ArxivAcquisitionObserver | None,
    *,
    stage: str,
    status: str,
    message: str,
    level: str = "info",
    duration_ms: int | None = None,
    error_type: str | None = None,
    fields: DiagnosticFields | None = None,
    exception: BaseException | None = None,
) -> None:
    if observer is None:
        return
    try:
        await observer.record(
            stage=stage,
            status=status,
            message=message,
            level=level,
            duration_ms=duration_ms,
            error_type=error_type,
            fields=fields,
            exception=exception,
        )
    except Exception:
        logger.warning("Failed to record arXiv acquisition diagnostic.", exc_info=True)


class ArxivAcquisitionDiagnosticAdapter:
    """Attach application correlation to framework-neutral acquisition events."""

    def __init__(
        self,
        recorder: DiagnosticRecorder,
        *,
        correlation: CorrelationSnapshot,
    ) -> None:
        self.recorder = recorder
        self.correlation = correlation.merge(pipeline_phase="arxiv_import")

    async def record(
        self,
        *,
        stage: str,
        status: str,
        message: str,
        level: str = "info",
        duration_ms: int | None = None,
        error_type: str | None = None,
        fields: DiagnosticFields | None = None,
        exception: BaseException | None = None,
    ) -> None:
        await self.recorder.record(
            DiagnosticEvent(
                event_name=f"document_pipeline.arxiv_import.{stage}.{status}",
                message=message,
                correlation=self.correlation,
                status=status,
                level=level,
                duration_ms=duration_ms,
                error_type=error_type,
                # Remote exception strings and submitted identifiers are never sent.
                error_message=None,
                fields=dict(fields or {}),
            ),
            exception=exception,
        )


def pdf_download_fields(
    *,
    byte_count: int,
    sha256: str,
) -> dict[str, JsonValue]:
    return {
        "remote_pdf_byte_count": byte_count,
        "remote_pdf_sha256": sha256,
    }


def source_fetch_fields(source: ArxivSourceFetch) -> dict[str, JsonValue]:
    fields: dict[str, JsonValue] = {"tex_source_status": source.status.value}
    if source.size_bytes is not None:
        fields["tex_source_byte_count"] = source.size_bytes
    if source.sha256 is not None:
        fields["tex_source_sha256"] = source.sha256
    if source.magic_type is not None:
        fields["tex_source_magic_type"] = source.magic_type.value
    return fields


__all__ = [
    "ArxivAcquisitionObserver",
    "ArxivAcquisitionDiagnosticAdapter",
    "observe_arxiv_acquisition_best_effort",
    "pdf_download_fields",
    "source_fetch_fields",
]
