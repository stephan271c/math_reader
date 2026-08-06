"""Adapters from statement extraction callbacks to application diagnostics.

doc_processing reports framework-neutral telemetry through observer callbacks.
This module adapts those callbacks to the application recorder and preserves
independent normalized LLM usage accounting.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.contracts import (
    CorrelationSnapshot,
    LlmUsageRecord,
    LlmUsageTelemetry,
)
from app.observability.llm_usage import NormalizedLlmUsageRecorder
from app.observability.stage_recorder import PipelineStageRecorder
from doc_processing.extraction.observability import StatementPipelineTelemetryRecord


class StatementPipelineTelemetryAdapter:
    """Translate framework-neutral extraction telemetry to app diagnostics.

    Standard diagnostics retain safe output-attempt metadata. Verbose diagnostics
    additionally retain per-chunk completion details.
    """

    def __init__(
        self,
        recorder: PipelineStageRecorder,
        *,
        verbose: bool,
    ) -> None:
        self.recorder = recorder
        self.verbose = verbose

    async def record(
        self,
        record: StatementPipelineTelemetryRecord,
    ) -> None:
        if not self.verbose and record.stage.value == "chunk_completed":
            return
        await self.recorder.record(
            stage=record.stage.value,
            status=record.status.value,
            message=_statement_telemetry_message(
                stage=record.stage.value,
                status=record.status.value,
            ),
            level=record.level,
            duration_ms=record.duration_ms,
            error_type=record.error_type,
            error_message=record.error_message,
            fields=record.fields,
        )


class StatementLlmUsageRecorder:
    """Persist LLM usage emitted by the statement extraction runner."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        *,
        document_id: UUID,
        operation: str,
        correlation: CorrelationSnapshot | None = None,
    ) -> None:
        self._usage_recorder = (
            NormalizedLlmUsageRecorder(session_factory, enabled=True)
            if settings.llm_usage_logging_enabled
            else None
        )
        self.document_id = document_id
        self._operation = operation
        self.correlation = (
            correlation
            or CorrelationSnapshot(
                document_id=document_id,
                pipeline_phase="statement_extraction",
            )
        ).merge(
            document_id=document_id,
            pipeline_phase="statement_extraction",
        )

    @property
    def operation(self) -> str:
        return self._operation

    async def record_llm_usage(self, telemetry: LlmUsageTelemetry) -> None:
        recorder = self._usage_recorder
        if recorder is None:
            return
        correlation = self.correlation.merge(llm_call_id=telemetry.llm_call_id)
        await recorder.record(
            LlmUsageRecord(
                operation=telemetry.operation,
                success=telemetry.success,
                correlation=correlation,
                metrics=telemetry.metrics,
                provider=telemetry.provider,
                model=telemetry.model,
                cost_source=telemetry.cost_source,
                error_type=telemetry.error_type,
                error_message=telemetry.error_message,
            )
        )


def _statement_telemetry_message(*, stage: str, status: str) -> str:
    messages = {
        ("chunks_planned", "completed"): "Statement extraction chunks planned.",
        ("chunks_planned", "failed"): "Statement extraction chunk planning failed.",
        ("chunk_completed", "completed"): (
            "Statement extraction chunk completed and cached."
        ),
        ("output_attempt", "completed"): (
            "Statement extraction output attempt accepted."
        ),
        ("output_attempt", "failed"): ("Statement extraction output attempt rejected."),
        ("cache_summary", "completed"): (
            "Statement extraction cache hit summary recorded."
        ),
        ("extraction_pipeline", "failed"): "Statement extraction pipeline failed.",
        ("progress", "failed"): "Statement extraction progress callback failed.",
    }
    return messages.get(
        (stage, status),
        f"Statement extraction {stage.replace('_', ' ')} {status}.",
    )
