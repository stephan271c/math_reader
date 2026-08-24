from __future__ import annotations

from decimal import Decimal
import logging
from uuid import uuid4

import pytest

from app.core.config import PipelineDiagnosticDetail
from app.ingestion.statement_observability import (
    StatementLlmUsageRecorder,
    StatementPipelineTelemetryAdapter,
)
from app.observability.contracts import (
    CorrelationSnapshot,
    LlmUsageMetrics,
    LlmUsageTelemetry,
)
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.llm_usage import NormalizedLlmUsageRecorder
from app.observability.metrics import MetricSample
from app.observability.stage_recorder import PipelineStageRecorder
from doc_processing.extraction.observability import (
    StatementPipelineTelemetryRecord,
    StatementTelemetryStage,
    StatementTelemetryStatus,
)
from tests.app.observability.logging_helpers import capture_app_logger


class _RecordingMetrics:
    def __init__(self) -> None:
        self.samples: list[MetricSample] = []

    def emit(self, sample: MetricSample) -> None:
        self.samples.append(sample)


async def test_statement_pipeline_adapter_keeps_metrics_best_effort(
    caplog,
) -> None:
    class BrokenMetrics:
        def emit(self, sample: MetricSample) -> None:
            del sample
            raise RuntimeError("metrics unavailable")

    recorder = PipelineStageRecorder(
        DiagnosticRecorder(BrokenMetrics()),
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
                fields={"chunk_count": 1},
            )
        )

    assert "Failed to emit diagnostic metrics" in caplog.text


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
            fields={"chunk_id": "chunk_001", "output_attempt": 1},
        ),
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.CHUNK_COMPLETED,
            status=StatementTelemetryStatus.COMPLETED,
            fields={"chunk_id": "chunk_001"},
        ),
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.CHECKPOINT_SUMMARY,
            status=StatementTelemetryStatus.COMPLETED,
            fields={"checkpointed_chunk_count": 1},
        ),
    ]

    for record in records:
        await adapter.record(record)

    assert [record["stage"] for record in recorded] == [
        StatementTelemetryStage.OUTPUT_ATTEMPT.value,
        StatementTelemetryStage.CHUNK_COMPLETED.value,
        StatementTelemetryStage.CHECKPOINT_SUMMARY.value,
    ]
    assert recorded[0]["fields"] == {
        "chunk_id": "chunk_001",
        "output_attempt": 1,
    }


async def test_statement_recorder_emits_llm_metrics_with_statement_context() -> None:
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
    metrics = _RecordingMetrics()
    recorder._usage_recorder = NormalizedLlmUsageRecorder(metrics)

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
            provider="openrouter",
            model="provider/model",
            cost_source="litellm_response",
        )
    )

    samples = {sample.name: sample for sample in metrics.samples}
    assert samples["math_reader_llm_input_tokens_total"].value == 10
    assert samples["math_reader_llm_cached_input_tokens_total"].value == 4
    assert samples["math_reader_llm_output_tokens_total"].value == 6
    assert samples["math_reader_llm_reasoning_tokens_total"].value == 2
    assert samples["math_reader_llm_cost_total"].value == Decimal("0.0012")
    assert all(
        tuple(sample.labels) == ("operation", "outcome") for sample in metrics.samples
    )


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
