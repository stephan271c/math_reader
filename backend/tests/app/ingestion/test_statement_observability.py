from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal
import logging
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.ingestion.statement_observability import (
    StatementLlmUsageRecorder,
    StatementPipelineTelemetryAdapter,
    statement_stage_recorder,
)
from app.observability.contracts import (
    CorrelationSnapshot,
    LlmUsageMetrics,
    LlmUsageTelemetry,
)
from app.observability.models import LlmUsageEvent
from doc_processing.extraction.observability import (
    StatementPipelineTelemetryRecord,
    StatementTelemetryStage,
    StatementTelemetryStatus,
)


@contextmanager
def capture_app_logger(caplog, level: int, logger_name: str):
    app_logger = logging.getLogger("app")
    app_logger.addHandler(caplog.handler)
    caplog.set_level(level, logger=logger_name)
    try:
        yield
    finally:
        app_logger.removeHandler(caplog.handler)


async def test_statement_pipeline_adapter_keeps_db_persistence_best_effort(
    caplog,
) -> None:
    class BrokenSessionFactory:
        def __call__(self):
            raise RuntimeError("db unavailable")

    recorder = statement_stage_recorder(
        BrokenSessionFactory(),
        Settings(_env_file=None),
        document_id=uuid4(),
        logger=logging.getLogger("tests.statement_observability"),
        logger_name="tests.statement_observability",
    )
    adapter = StatementPipelineTelemetryAdapter(recorder)

    with capture_app_logger(caplog, logging.WARNING, "app.observability.service"):
        await adapter.record(
            StatementPipelineTelemetryRecord(
                stage=StatementTelemetryStage.CHUNKS_PLANNED,
                status=StatementTelemetryStatus.COMPLETED,
                payload_json={"chunk_count": 1},
            )
        )

    assert "Failed to record observability event." in caplog.text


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
        logger=logging.getLogger("tests.statement_observability"),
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
                cost_usd=Decimal("0.0012"),
            ),
            provider="openrouter",
            model="provider/model",
            cost_source="litellm_response",
            raw_usage_json={"prompt_tokens": 10},
            raw_response_metadata_json={"model": "provider/model"},
            observability_metadata_json={
                "chunk": {
                    "chunk_id": "chunk_001",
                    "chunk_index": 1,
                    "chunk_total": 1,
                    "chunk_char_count": 16,
                    "source_offsets": {"start": 0, "end": 16},
                }
            },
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
    assert event.cost_usd == Decimal("0.00120000")
    assert event.cost_source == "litellm_response"
    assert event.raw_usage_json == {"prompt_tokens": 10}
    assert event.observability_metadata_json == {
        "chunk": {
            "chunk_id": "chunk_001",
            "chunk_index": 1,
            "chunk_total": 1,
            "chunk_char_count": 16,
            "source_offsets": {"start": 0, "end": 16},
        }
    }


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
        logger=logging.getLogger("tests.statement_observability"),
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


async def test_statement_llm_usage_recorder_propagates_mapping_errors(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SentinelMappingError(RuntimeError):
        pass

    def fail_llm_usage_mapping(self: CorrelationSnapshot) -> dict[str, object]:
        raise SentinelMappingError("statement llm usage mapping bug")

    monkeypatch.setattr(
        CorrelationSnapshot,
        "to_llm_usage_db_kwargs",
        fail_llm_usage_mapping,
    )
    document_id = uuid4()
    recorder = StatementLlmUsageRecorder(
        session_factory,
        Settings(_env_file=None),
        document_id=document_id,
        operation="statement_extraction",
        logger=logging.getLogger("tests.statement_observability"),
    )

    with pytest.raises(
        SentinelMappingError,
        match="statement llm usage mapping bug",
    ):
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
