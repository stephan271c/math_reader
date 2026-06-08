from __future__ import annotations

from decimal import Decimal
import logging
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.contracts import CorrelationSnapshot, LlmUsageRecord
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
    logger: logging.Logger,
    logger_name: str,
) -> PipelineStageRecorder:
    return PipelineStageRecorder(
        session_factory,
        settings,
        document_id=document_id,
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
            stage=record.stage,
            status=record.status,
            message=_statement_telemetry_message(
                stage=record.stage,
                status=record.status,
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
        logger: logging.Logger,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.document_id = document_id
        self.logger = logger

    async def record_llm_usage(
        self,
        *,
        operation: str,
        success: bool,
        llm_call_id: str,
        provider: str | None = None,
        model: str | None = None,
        input_tokens: int | None = None,
        cached_input_tokens: int | None = None,
        output_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        total_tokens: int | None = None,
        cost_usd: Decimal | None = None,
        cost_source: str | None = None,
        duration_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        raw_usage_json: dict[str, Any] | None = None,
        raw_response_metadata_json: dict[str, Any] | None = None,
        observability_metadata_json: dict[str, Any] | None = None,
    ) -> None:
        correlation = _statement_correlation(self.document_id).merge(
            llm_call_id=llm_call_id
        )
        self.logger.info(
            "Statement extraction LiteLLM call recorded.",
            extra={
                **correlation.to_logger_extra(),
                "llm_operation": operation,
                "llm_provider": provider,
                "llm_model": model,
                "llm_success": success,
                "duration_ms": duration_ms,
                "error_type": error_type,
                "error_message": error_message,
            },
        )
        try:
            await ObservabilityService(
                self.session_factory,
                self.settings,
            ).record_llm_usage_record(
                LlmUsageRecord(
                    operation=operation,
                    success=success,
                    correlation=correlation,
                    provider=provider,
                    model=model,
                    input_tokens=input_tokens,
                    cached_input_tokens=cached_input_tokens,
                    output_tokens=output_tokens,
                    reasoning_tokens=reasoning_tokens,
                    total_tokens=total_tokens,
                    cost_usd=cost_usd,
                    cost_source=cost_source,
                    duration_ms=duration_ms,
                    error_type=error_type,
                    error_message=error_message,
                    raw_usage_json=raw_usage_json,
                    raw_response_metadata_json=raw_response_metadata_json,
                    observability_metadata_json=observability_metadata_json,
                )
            )
        except Exception:
            self.logger.warning(
                "Failed to record statement extraction LLM usage event.",
                exc_info=True,
            )


def _statement_correlation(document_id: UUID) -> CorrelationSnapshot:
    return CorrelationSnapshot.from_context().merge(
        document_id=document_id,
        pipeline_phase="statement_extraction",
    )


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
