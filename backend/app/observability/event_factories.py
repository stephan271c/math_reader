"""Pure builders for observability event records.

Factories in this module create structured ObservabilityEventRecord values.
They do not log or write database rows; callers choose the emitter boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.observability.contracts import (
    CorrelationSnapshot,
    ObservabilityEventRecord,
    ObservedStageEvent,
)


@dataclass(frozen=True, slots=True)
class PipelineEventFactory:
    """Build Celery task lifecycle records without emitting them."""

    logger_name: str

    def lifecycle_record(
        self,
        *,
        pipeline_phase: str,
        status: str,
        message: str,
        correlation: CorrelationSnapshot,
        level: str = "info",
        duration_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        retry_attempt: int | None = None,
    ) -> ObservabilityEventRecord:
        return ObservabilityEventRecord(
            event_type=self.event_type(pipeline_phase, status),
            message=message,
            level=level,
            logger_name=self.logger_name,
            status=status,
            duration_ms=duration_ms,
            error_type=error_type,
            error_message=error_message,
            correlation=correlation.merge(pipeline_phase=pipeline_phase),
            payload_json=self.payload(status=status, retry_attempt=retry_attempt),
        )

    def enqueue_record(
        self,
        *,
        pipeline_phase: str,
        message: str,
        correlation: CorrelationSnapshot,
        retry_attempt: int | None = None,
        parent_request_id: str | None = None,
    ) -> ObservabilityEventRecord:
        return ObservabilityEventRecord(
            event_type=self.event_type(pipeline_phase, "enqueued"),
            message=message,
            level="info",
            logger_name=self.logger_name,
            correlation=correlation.merge(pipeline_phase=pipeline_phase),
            status="enqueued",
            payload_json=self.payload(
                status="enqueued",
                retry_attempt=retry_attempt,
                parent_request_id=parent_request_id,
            ),
        )

    @staticmethod
    def event_type(pipeline_phase: str, status: str) -> str:
        return f"document_pipeline.{pipeline_phase}.{status}"

    @staticmethod
    def payload(
        *,
        status: str,
        retry_attempt: int | None,
        parent_request_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"status": status}
        if retry_attempt is not None:
            payload["retry_attempt"] = retry_attempt
        if parent_request_id is not None:
            payload["parent_request_id"] = parent_request_id
        return payload


@dataclass(frozen=True, slots=True)
class StageEventFactory:
    """Build stage records with stable event type and reserved payload identity."""

    pipeline_phase: str
    event_type_prefix: str
    logger_name: str
    include_duration_and_error_in_payload: bool = False

    def record(
        self,
        *,
        stage: str,
        status: str,
        message: str,
        correlation: CorrelationSnapshot,
        level: str = "info",
        duration_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        payload_json: dict[str, Any] | None = None,
    ) -> ObservabilityEventRecord:
        stage_event = ObservedStageEvent(stage=stage, status=status)
        return ObservabilityEventRecord(
            level=level,
            event_type=stage_event.event_type(self.event_type_prefix),
            message=message,
            logger_name=self.logger_name,
            status=stage_event.status,
            duration_ms=duration_ms,
            error_type=error_type,
            error_message=error_message,
            payload_json=stage_event.payload(
                include_duration_and_error=(self.include_duration_and_error_in_payload),
                duration_ms=duration_ms,
                error_type=error_type,
                error_message=error_message,
                payload_json=payload_json,
            ),
            correlation=correlation.merge(pipeline_phase=self.pipeline_phase),
        )

    @staticmethod
    def log_identity(
        record: ObservabilityEventRecord,
        *,
        stage_log_extra_key: str,
    ) -> dict[str, str]:
        stage_event = ObservedStageEvent.from_record(record)
        return {
            stage_log_extra_key: stage_event.stage,
            "pipeline_status": stage_event.status,
        }

    def payload(
        self,
        *,
        stage: str,
        status: str,
        duration_ms: int | None,
        error_type: str | None,
        error_message: str | None,
        payload_json: dict[str, Any] | None,
    ) -> dict[str, Any]:
        return ObservedStageEvent(stage=stage, status=status).payload(
            include_duration_and_error=self.include_duration_and_error_in_payload,
            duration_ms=duration_ms,
            error_type=error_type,
            error_message=error_message,
            payload_json=payload_json,
        )
