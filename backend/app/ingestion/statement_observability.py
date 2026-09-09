"""Adapters from statement extraction callbacks to application diagnostics.

doc_processing reports framework-neutral telemetry through observer callbacks.
This module adapts those callbacks to the application recorder and preserves
independent normalized LLM usage accounting.
"""

from __future__ import annotations

from uuid import UUID

from app.observability.contracts import CorrelationSnapshot, LlmUsageRecord
from app.observability.llm_usage import NormalizedLlmUsageRecorder
from app.observability.stage_recorder import PipelineStageRecorder
from doc_processing.llm_io.telemetry import LlmUsageTelemetry
from doc_processing.extraction.observability import StatementPipelineTelemetryRecord


class StatementPipelineTelemetryAdapter:
    """Translate framework-neutral extraction telemetry to app diagnostics."""

    def __init__(self, recorder: PipelineStageRecorder) -> None:
        self.recorder = recorder

    async def record(
        self,
        record: StatementPipelineTelemetryRecord,
    ) -> None:
        await self.recorder.record(
            stage=record.stage.value,
            status=record.status.value,
            level=record.level,
            duration_ms=record.duration_ms,
            error_type=record.error_type,
        )


class StatementLlmUsageRecorder:
    """Persist LLM usage emitted by the statement extraction runner."""

    def __init__(
        self,
        *,
        document_id: UUID,
        operation: str,
        correlation: CorrelationSnapshot | None = None,
        pipeline_phase: str = "statement_extraction",
    ) -> None:
        self._usage_recorder = NormalizedLlmUsageRecorder()
        self.document_id = document_id
        self._operation = operation
        self.correlation = (
            correlation
            or CorrelationSnapshot(
                document_id=document_id,
                pipeline_phase=pipeline_phase,
            )
        ).merge(
            document_id=document_id,
            pipeline_phase=pipeline_phase,
        )

    @property
    def operation(self) -> str:
        return self._operation

    async def record_llm_usage(self, telemetry: LlmUsageTelemetry) -> None:
        correlation = self.correlation.merge(llm_call_id=telemetry.llm_call_id)
        await self._usage_recorder.record(
            LlmUsageRecord(
                operation=telemetry.operation,
                success=telemetry.success,
                correlation=correlation,
                metrics=telemetry.metrics,
                error_type=telemetry.error_type,
                cancelled=telemetry.cancelled,
            )
        )
