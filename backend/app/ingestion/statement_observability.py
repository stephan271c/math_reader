"""Adapters from statement extraction callbacks to app observability.

doc_processing reports framework-neutral telemetry through observer callbacks.
This module adapts those callbacks to PipelineStageRecorder and
ObservabilityService so app code owns logging and database persistence.
"""

from __future__ import annotations

import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.contracts import (
    CorrelationSnapshot,
    LlmUsageRecord,
    LlmUsageTelemetry,
)
from app.observability.service import ObservabilityService
from app.observability.stage_recorder import (
    PipelineStageRecorder,
    StageRecorderConfig,
)
from doc_processing.extraction.observability import StatementPipelineTelemetryRecord


STATEMENT_STAGE_RECORDER = StageRecorderConfig(
    pipeline_phase="statement_extraction",
    event_type_prefix="document_pipeline.statement_extraction",
    stage_log_extra_key="statement_stage",
    db_failure_message="Failed to record statement extraction observability event.",
)


def statement_stage_recorder(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    *,
    document_id: UUID,
    correlation: CorrelationSnapshot | None = None,
    logger: logging.Logger,
    logger_name: str,
) -> PipelineStageRecorder:
    return PipelineStageRecorder(
        session_factory,
        settings,
        document_id=document_id,
        correlation=correlation
        or CorrelationSnapshot(
            document_id=document_id,
            pipeline_phase=STATEMENT_STAGE_RECORDER.pipeline_phase,
        ),
        logger=logger,
        logger_name=logger_name,
        config=STATEMENT_STAGE_RECORDER,
    )


class StatementPipelineTelemetryAdapter:
    def __init__(self, recorder: PipelineStageRecorder) -> None:
        self.recorder = recorder

    async def record(
        self,
        record: StatementPipelineTelemetryRecord,
    ) -> None:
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
            payload_json=record.payload_json,
        )


def statement_pipeline_observer(
    recorder: PipelineStageRecorder,
) -> StatementPipelineTelemetryAdapter:
    return StatementPipelineTelemetryAdapter(recorder)


class StatementLlmUsageRecorder:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        *,
        document_id: UUID,
        operation: str,
        correlation: CorrelationSnapshot | None = None,
        logger: logging.Logger,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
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
        self.logger = logger

    @property
    def operation(self) -> str:
        return self._operation

    async def record_llm_usage(self, telemetry: LlmUsageTelemetry) -> None:
        correlation = _statement_correlation(
            base_correlation=self.correlation,
            llm_call_id=telemetry.llm_call_id,
        )
        self.logger.info(
            "Statement extraction LiteLLM call recorded.",
            extra={
                **correlation.to_logger_extra(),
                "llm_operation": telemetry.operation,
                "llm_provider": telemetry.provider,
                "llm_model": telemetry.model,
                "llm_success": telemetry.success,
                "duration_ms": telemetry.duration_ms,
                "error_type": telemetry.error_type,
                "error_message": telemetry.error_message,
            },
        )
        try:
            await ObservabilityService(
                self.session_factory,
                self.settings,
            ).record_llm_usage_record(
                LlmUsageRecord(
                    operation=telemetry.operation,
                    success=telemetry.success,
                    correlation=correlation,
                    provider=telemetry.provider,
                    model=telemetry.model,
                    input_tokens=telemetry.input_tokens,
                    cached_input_tokens=telemetry.cached_input_tokens,
                    output_tokens=telemetry.output_tokens,
                    reasoning_tokens=telemetry.reasoning_tokens,
                    total_tokens=telemetry.total_tokens,
                    cost_usd=telemetry.cost_usd,
                    cost_source=telemetry.cost_source,
                    duration_ms=telemetry.duration_ms,
                    error_type=telemetry.error_type,
                    error_message=telemetry.error_message,
                    raw_usage_json=telemetry.raw_usage_json,
                    raw_response_metadata_json=telemetry.raw_response_metadata_json,
                    observability_metadata_json=telemetry.observability_metadata_json,
                )
            )
        except Exception:
            self.logger.warning(
                "Failed to record statement extraction LLM usage event.",
                exc_info=True,
            )


def _statement_correlation(
    *,
    base_correlation: CorrelationSnapshot,
    llm_call_id: str,
) -> CorrelationSnapshot:
    return base_correlation.merge(llm_call_id=llm_call_id)


def _statement_telemetry_message(*, stage: str, status: str) -> str:
    messages = {
        ("chunks_planned", "completed"): "Statement extraction chunks planned.",
        ("chunks_planned", "failed"): "Statement extraction chunk planning failed.",
        ("llm_chunk_request", "started"): (
            "Statement extraction LLM chunk request started."
        ),
        ("llm_chunk_request", "completed"): (
            "Statement extraction LLM chunk request completed."
        ),
        ("llm_chunk_request", "failed"): (
            "Statement extraction LLM chunk request failed."
        ),
        ("llm_chunk_normalization", "started"): (
            "Statement extraction LLM chunk normalization started."
        ),
        ("llm_chunk_normalization", "completed"): (
            "Statement extraction LLM chunk normalization completed."
        ),
        ("llm_chunk_normalization", "failed"): (
            "Statement extraction LLM chunk normalization failed."
        ),
        ("extraction_cache_write", "started"): (
            "Statement extraction cache write started."
        ),
        ("extraction_cache_write", "completed"): (
            "Statement extraction cache write completed."
        ),
        ("extraction_cache_write", "failed"): (
            "Statement extraction cache write failed."
        ),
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
