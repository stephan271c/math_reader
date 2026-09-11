from __future__ import annotations

from decimal import Decimal
import json
import logging
from uuid import uuid4

import pytest

from app.core.config import PipelineDiagnosticDetail
from app.ingestion.statement_observability import (
    StatementLlmUsageRecorder,
    StatementPipelineTelemetryAdapter,
)
from app.observability.contracts import CorrelationSnapshot
from app.observability.diagnostics import DiagnosticRecorder
import app.observability.diagnostics as diagnostics
from app.observability.llm_usage import NormalizedLlmUsageRecorder
from app.observability.stage_recorder import PipelineStageRecorder
from doc_processing.llm_io.telemetry import LlmUsageMetrics, LlmUsageTelemetry
from doc_processing.extraction.observability import (
    StatementPipelineTelemetryRecord,
    StatementTelemetryStage,
    StatementTelemetryStatus,
)
from tests.app.observability.logging_helpers import capture_app_logger


async def test_statement_pipeline_adapter_keeps_logging_best_effort(
    caplog, monkeypatch
) -> None:
    def broken_log(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("logging unavailable")

    monkeypatch.setattr(diagnostics.logger, "log", broken_log)
    recorder = PipelineStageRecorder(
        DiagnosticRecorder(),
        detail=PipelineDiagnosticDetail.STANDARD,
        document_id=uuid4(),
        correlation=CorrelationSnapshot(pipeline_phase="statement_extraction"),
        pipeline_phase="statement_extraction",
        event_name_prefix="document_pipeline.statement_extraction",
    )
    adapter = StatementPipelineTelemetryAdapter(recorder)
    with capture_app_logger(caplog, logging.WARNING, "app.observability.diagnostics"):
        await adapter.record(
            StatementPipelineTelemetryRecord(
                stage=StatementTelemetryStage.CHUNKS_PLANNED,
                status=StatementTelemetryStatus.COMPLETED,
            )
        )

    assert "Failed to emit diagnostic log for" in caplog.text


async def test_statement_pipeline_adapter_translates_records_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = PipelineStageRecorder(
        DiagnosticRecorder(),
        detail=PipelineDiagnosticDetail.STANDARD,
        document_id=uuid4(),
        correlation=CorrelationSnapshot(pipeline_phase="statement_extraction"),
        pipeline_phase="statement_extraction",
        event_name_prefix="document_pipeline.statement_extraction",
    )
    recorded: list[dict[str, object]] = []

    async def capture_record(**kwargs) -> None:
        recorded.append(kwargs)

    monkeypatch.setattr(recorder, "record", capture_record)
    adapter = StatementPipelineTelemetryAdapter(recorder)
    records = [
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.OUTPUT_ATTEMPT,
            status=StatementTelemetryStatus.COMPLETED,
        ),
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.CHUNK_COMPLETED,
            status=StatementTelemetryStatus.COMPLETED,
        ),
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.CHECKPOINT_SUMMARY,
            status=StatementTelemetryStatus.COMPLETED,
        ),
    ]

    for record in records:
        await adapter.record(record)

    assert [record["stage"] for record in recorded] == [
        StatementTelemetryStage.OUTPUT_ATTEMPT.value,
        StatementTelemetryStage.CHUNK_COMPLETED.value,
        StatementTelemetryStage.CHECKPOINT_SUMMARY.value,
    ]
    assert all("fields" not in record for record in recorded)


async def test_statement_recorder_logs_complete_usage_with_statement_context(
    caplog,
) -> None:
    document_id = uuid4()
    recorder = StatementLlmUsageRecorder(
        document_id=document_id,
        operation="statement_extraction",
        correlation=CorrelationSnapshot(
            document_id=document_id,
            celery_task_id="statement-task-id",
            parent_request_id="req_parent",
            pipeline_phase="statement_extraction",
        ),
    )
    with capture_app_logger(caplog, logging.INFO, "app"):
        await recorder.record_llm_usage(
            LlmUsageTelemetry(
                operation="statement_extraction",
                success=True,
                llm_call_id="llm-call-id",
                metrics=LlmUsageMetrics(
                    input_tokens=10,
                    cached_input_tokens=4,
                    output_tokens=6,
                    reasoning_tokens=2,
                    total_tokens=16,
                    cost=Decimal("0.0012"),
                ),
            ),
        )

    [record] = caplog.records
    assert json.loads(record.getMessage().removeprefix("diagnostic=")) == {
        "event": "llm.usage",
        "operation": "statement_extraction",
        "outcome": "success",
        "correlation": {
            "document_id": str(document_id),
            "celery_task_id": "statement-task-id",
            "parent_request_id": "req_parent",
            "pipeline_phase": "statement_extraction",
            "llm_call_id": "llm-call-id",
        },
        "input_tokens": 10,
        "cached_input_tokens": 4,
        "output_tokens": 6,
        "reasoning_tokens": 2,
        "total_tokens": 16,
        "cost": "0.0012",
    }


@pytest.mark.parametrize(
    "pipeline_diagnostic_detail",
    [
        PipelineDiagnosticDetail.OFF,
        PipelineDiagnosticDetail.STANDARD,
        PipelineDiagnosticDetail.VERBOSE,
    ],
)
async def test_statement_usage_emits_without_redundant_info_log(
    caplog: pytest.LogCaptureFixture,
    pipeline_diagnostic_detail: PipelineDiagnosticDetail,
) -> None:
    document_id = uuid4()
    llm_call_id = f"llm-{pipeline_diagnostic_detail.value}-call-id"
    recorder = StatementLlmUsageRecorder(
        document_id=document_id,
        operation="statement_extraction",
    )

    with caplog.at_level(logging.INFO):
        await recorder.record_llm_usage(
            LlmUsageTelemetry(
                operation="statement_extraction",
                success=True,
                llm_call_id=llm_call_id,
                metrics=LlmUsageMetrics(total_tokens=3),
            )
        )

    assert "Statement extraction LiteLLM call recorded." not in caplog.text


async def test_statement_usage_preserves_cancellation_and_correlation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    recorder = StatementLlmUsageRecorder(
        document_id=document_id,
        operation="statement_extraction",
        correlation=CorrelationSnapshot(parent_request_id="req_parent"),
    )
    records = []

    async def capture_record(self, record) -> None:
        records.append(record)

    monkeypatch.setattr(NormalizedLlmUsageRecorder, "record", capture_record)
    metrics = LlmUsageMetrics(duration_ms=12)
    await recorder.record_llm_usage(
        LlmUsageTelemetry(
            operation="statement_extraction",
            success=False,
            llm_call_id="llm-cancelled",
            metrics=metrics,
            error_type="CancelledError",
            cancelled=True,
        )
    )

    [record] = records
    assert record.outcome == "cancelled"
    assert record.error_type == "CancelledError"
    assert record.metrics is metrics
    assert record.correlation.document_id == document_id
    assert record.correlation.parent_request_id == "req_parent"
    assert record.correlation.llm_call_id == "llm-cancelled"
    assert record.correlation.pipeline_phase == "statement_extraction"
