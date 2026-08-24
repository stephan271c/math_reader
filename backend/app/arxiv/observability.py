"""Safe, document-correlated diagnostics for arXiv acquisition."""

from __future__ import annotations

from typing import Protocol

from app.observability.contracts import CorrelationSnapshot, DiagnosticEvent
from app.observability.diagnostics import DiagnosticRecorder


class ArxivAcquisitionObserver(Protocol):
    async def record(
        self,
        *,
        stage: str,
        status: str,
        level: str = "info",
        duration_ms: int | None = None,
        error_type: str | None = None,
    ) -> None: ...


async def observe_arxiv_acquisition_best_effort(
    observer: ArxivAcquisitionObserver | None,
    *,
    stage: str,
    status: str,
    level: str = "info",
    duration_ms: int | None = None,
    error_type: str | None = None,
) -> None:
    if observer is None:
        return
    try:
        await observer.record(
            stage=stage,
            status=status,
            level=level,
            duration_ms=duration_ms,
            error_type=error_type,
        )
    except Exception:  # noqa: BLE001
        return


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
        level: str = "info",
        duration_ms: int | None = None,
        error_type: str | None = None,
    ) -> None:
        await self.recorder.record(
            DiagnosticEvent(
                event_name=f"document_pipeline.arxiv_import.{stage}.{status}",
                correlation=self.correlation,
                status=status,
                level=level,
                duration_ms=duration_ms,
                error_type=error_type,
            )
        )


__all__ = [
    "ArxivAcquisitionObserver",
    "ArxivAcquisitionDiagnosticAdapter",
    "observe_arxiv_acquisition_best_effort",
]
