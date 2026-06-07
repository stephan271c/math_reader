from __future__ import annotations

from decimal import Decimal
import logging
from uuid import uuid4

from sqlalchemy import select

from app.core.config import Settings
from app.ingestion.statement_observability import StatementExtractionStageRecorder
from app.observability.models import LlmUsageEvent, ObservabilityEvent


async def test_statement_recorder_persists_llm_usage_with_statement_context(
    session_factory,
) -> None:
    document_id = uuid4()
    recorder = StatementExtractionStageRecorder(
        session_factory,
        Settings(_env_file=None),
        document_id=document_id,
        logger=logging.getLogger("tests.statement_observability"),
        logger_name="tests.statement_observability",
    )

    await recorder.record_llm_usage(
        operation="statement_extraction",
        success=True,
        llm_call_id="llm-call-id",
        provider="openrouter",
        model="provider/model",
        input_tokens=10,
        cached_input_tokens=4,
        output_tokens=6,
        reasoning_tokens=2,
        total_tokens=16,
        cost_usd=Decimal("0.0012"),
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

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(LlmUsageEvent).where(LlmUsageEvent.document_id == document_id)
            )
        ).one()

    assert event.operation == "statement_extraction"
    assert event.pipeline_phase == "statement_extraction"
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


async def test_statement_recorder_db_failure_does_not_raise(
    session_factory,
    monkeypatch,
) -> None:
    class _BrokenObservabilityService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def record_event(self, **kwargs) -> None:
            raise RuntimeError("db unavailable")

    monkeypatch.setattr(
        "app.ingestion.statement_observability.ObservabilityService",
        _BrokenObservabilityService,
    )
    recorder = StatementExtractionStageRecorder(
        session_factory,
        Settings(_env_file=None),
        document_id=uuid4(),
        logger=logging.getLogger("tests.statement_observability"),
        logger_name="tests.statement_observability",
    )

    await recorder.record(
        stage="source_ocr",
        status="loaded",
        message="Statement extraction source OCR loaded.",
    )

    async with session_factory() as session:
        events = (await session.scalars(select(ObservabilityEvent))).all()

    assert events == []
