from __future__ import annotations

from decimal import Decimal
import logging
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from app.core.config import PipelineDiagnosticDetail, Settings
from app.ingestion.statement_observability import (
    StatementLlmUsageRecorder,
    StatementPipelineTelemetryAdapter,
)
from app.observability.contracts import (
    CorrelationSnapshot,
    LlmUsageMetrics,
    LlmUsageTelemetry,
)
from app.observability.models import LlmUsageEvent
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.stage_recorder import PipelineStageRecorder
from doc_processing.extraction.observability import (
    StatementPipelineTelemetryRecord,
    StatementTelemetryStage,
    StatementTelemetryStatus,
)
from tests.app.observability.logging_helpers import capture_app_logger


async def test_statement_pipeline_adapter_keeps_db_persistence_best_effort(
    caplog,
) -> None:
    class BrokenSessionFactory:
        def __call__(self):
            raise OperationalError("connect", {}, RuntimeError("db unavailable"))

    settings = Settings(_env_file=None, diagnostic_event_persistence_enabled=True)
    recorder = PipelineStageRecorder(
        DiagnosticRecorder(BrokenSessionFactory(), settings),
        detail=PipelineDiagnosticDetail.STANDARD,
        document_id=uuid4(),
        correlation=CorrelationSnapshot(pipeline_phase="statement_extraction"),
        pipeline_phase="statement_extraction",
        event_name_prefix="document_pipeline.statement_extraction",
    )
    adapter = StatementPipelineTelemetryAdapter(
        recorder,
        verbose=False,
    )
    with capture_app_logger(caplog, logging.WARNING, "app.observability.diagnostics"):
        await adapter.record(
            StatementPipelineTelemetryRecord(
                stage=StatementTelemetryStage.CHUNKS_PLANNED,
                status=StatementTelemetryStatus.COMPLETED,
                fields={"chunk_count": 1},
            )
        )

    assert "Failed to persist diagnostic event" in caplog.text


@pytest.mark.parametrize(
    ("verbose", "expected_stages", "expect_detailed_fields"),
    [
        (
            False,
            [StatementTelemetryStage.CACHE_SUMMARY],
            False,
        ),
        (
            True,
            [
                StatementTelemetryStage.STRUCTURAL_RECONCILIATION,
                StatementTelemetryStage.CHUNK_COMPLETED,
                StatementTelemetryStage.CACHE_SUMMARY,
            ],
            True,
        ),
    ],
)
async def test_statement_pipeline_adapter_applies_level_filtering(
    monkeypatch: pytest.MonkeyPatch,
    verbose: bool,
    expected_stages: list[StatementTelemetryStage],
    expect_detailed_fields: bool,
) -> None:
    settings = Settings(_env_file=None)
    recorder = PipelineStageRecorder(
        DiagnosticRecorder(None, settings),
        detail=(
            PipelineDiagnosticDetail.VERBOSE
            if verbose
            else PipelineDiagnosticDetail.STANDARD
        ),
        document_id=uuid4(),
        correlation=CorrelationSnapshot(pipeline_phase="statement_extraction"),
        pipeline_phase="statement_extraction",
        event_name_prefix="document_pipeline.statement_extraction",
    )
    recorded: list[dict[str, object]] = []

    async def capture_record(**kwargs) -> None:
        recorded.append(kwargs)

    monkeypatch.setattr(recorder, "record", capture_record)
    adapter = StatementPipelineTelemetryAdapter(
        recorder,
        verbose=verbose,
    )
    records = [
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.STRUCTURAL_RECONCILIATION,
            status=StatementTelemetryStatus.STARTED,
        ),
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.CHUNK_COMPLETED,
            status=StatementTelemetryStatus.COMPLETED,
            fields={"chunk_id": "chunk_001"},
        ),
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.CACHE_SUMMARY,
            status=StatementTelemetryStatus.COMPLETED,
            fields={
                "cached_chunk_count": 1,
                "cached_chunk_ids": ["chunk_001"],
            },
        ),
    ]

    for record in records:
        await adapter.record(record)

    assert [record["stage"] for record in recorded] == [
        stage.value for stage in expected_stages
    ]
    cache_fields = recorded[-1]["fields"]
    assert isinstance(cache_fields, dict)
    assert ("cached_chunk_ids" in cache_fields) is expect_detailed_fields


async def test_statement_recorder_persists_llm_usage_with_statement_context(
    session_factory,
) -> None:
    document_id = uuid4()
    recorder = StatementLlmUsageRecorder(
        session_factory,
        Settings(_env_file=None),
        document_id=document_id,
        operation="statement_extraction",
        correlation=CorrelationSnapshot(
            document_id=document_id,
            celery_task_id="statement-task-id",
            parent_request_id="req_parent",
            pipeline_phase="statement_extraction",
        ),
    )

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

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(LlmUsageEvent).where(LlmUsageEvent.document_id == document_id)
            )
        ).one()

    assert event.operation == "statement_extraction"
    assert event.pipeline_phase == "statement_extraction"
    assert event.celery_task_id == "statement-task-id"
    assert event.parent_request_id == "req_parent"
    assert event.llm_call_id == "llm-call-id"
    assert event.provider == "openrouter"
    assert event.model == "provider/model"
    assert event.input_tokens == 10
    assert event.cached_input_tokens == 4
    assert event.output_tokens == 6
    assert event.reasoning_tokens == 2
    assert event.total_tokens == 16
    assert event.cost == Decimal("0.00120000")
    assert event.cost_source == "litellm_response"
    assert not hasattr(event, "raw_usage_json")


@pytest.mark.parametrize(
    "pipeline_diagnostic_detail",
    [
        PipelineDiagnosticDetail.OFF,
        PipelineDiagnosticDetail.STANDARD,
        PipelineDiagnosticDetail.VERBOSE,
    ],
)
async def test_statement_usage_persists_without_redundant_info_log(
    session_factory,
    caplog: pytest.LogCaptureFixture,
    pipeline_diagnostic_detail: PipelineDiagnosticDetail,
) -> None:
    document_id = uuid4()
    llm_call_id = f"llm-{pipeline_diagnostic_detail.value}-call-id"
    recorder = StatementLlmUsageRecorder(
        session_factory,
        Settings(
            _env_file=None,
            pipeline_diagnostic_detail=pipeline_diagnostic_detail,
            llm_usage_logging_enabled=True,
        ),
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
    async with session_factory() as session:
        event = (
            await session.scalars(
                select(LlmUsageEvent).where(LlmUsageEvent.document_id == document_id)
            )
        ).one()
    assert event.llm_call_id == llm_call_id
    assert event.total_tokens == 3


async def test_statement_llm_usage_db_failure_does_not_raise() -> None:
    class BrokenSessionFactory:
        def __call__(self):
            raise RuntimeError("db unavailable")

    document_id = uuid4()
    recorder = StatementLlmUsageRecorder(
        BrokenSessionFactory(),
        Settings(_env_file=None),
        document_id=document_id,
        operation="statement_extraction",
    )

    await recorder.record_llm_usage(
        LlmUsageTelemetry(
            operation="statement_extraction",
            success=False,
            llm_call_id="llm-call-id",
            metrics=LlmUsageMetrics(duration_ms=1),
            error_type="RuntimeError",
            error_message="model unavailable",
        )
    )
