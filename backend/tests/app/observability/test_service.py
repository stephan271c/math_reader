from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal
import logging
from uuid import uuid4

from sqlalchemy import select

from app.core.config import Settings
from app.observability.context import bind_correlation_context
from app.observability.models import LlmUsageEvent, ObservabilityEvent
from app.observability.service import ObservabilityService


@contextmanager
def capture_app_logger(caplog, level: int, logger_name: str):
    app_logger = logging.getLogger("app")
    app_logger.addHandler(caplog.handler)
    caplog.set_level(level, logger=logger_name)
    try:
        yield
    finally:
        app_logger.removeHandler(caplog.handler)


async def test_observability_service_records_event_with_current_context(
    session_factory,
) -> None:
    service = ObservabilityService(session_factory, Settings(_env_file=None))
    document_id = uuid4()

    with bind_correlation_context(
        request_id="req_service",
        document_id=document_id,
        pipeline_phase="statement_extraction",
    ):
        await service.record_event(
            event_type="pipeline.step",
            message="Step completed.",
            level="info",
            payload_json={"step": "normalize"},
        )

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.request_id == "req_service"
                )
            )
        ).one()

    assert event.document_id == document_id
    assert event.pipeline_phase == "statement_extraction"
    assert event.payload_json == {"step": "normalize"}


async def test_observability_service_ignores_llm_call_id_for_generic_events(
    session_factory,
) -> None:
    service = ObservabilityService(session_factory, Settings(_env_file=None))

    with bind_correlation_context(request_id="req_event_llm", llm_call_id="call_1"):
        await service.record_event(
            event_type="generic.event",
            message="Generic event completed.",
            correlation={"llm_call_id": "call_2"},
        )

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.request_id == "req_event_llm"
                )
            )
        ).one()

    assert event.event_type == "generic.event"


async def test_observability_service_swallow_db_failures(caplog) -> None:
    class BrokenSessionFactory:
        def __call__(self):
            raise RuntimeError("database unavailable")

    service = ObservabilityService(BrokenSessionFactory(), Settings(_env_file=None))

    with capture_app_logger(caplog, logging.WARNING, "app.observability.service"):
        await service.record_event(
            event_type="test.failure",
            message="Will not persist.",
        )

    assert [
        record.message
        for record in caplog.records
        if record.name == "app.observability.service"
    ] == ["Failed to record observability event."]


async def test_observability_service_records_llm_usage_with_nullable_usage_and_cost(
    session_factory,
) -> None:
    service = ObservabilityService(session_factory, Settings(_env_file=None))

    with bind_correlation_context(request_id="req_llm", llm_call_id="call_1"):
        await service.record_llm_usage(
            operation="pdf_chat",
            success=True,
            model="test-model",
            cost_usd=Decimal("0.12345678"),
            raw_usage_json={"total_tokens": None},
            observability_metadata_json={"safe": "metadata"},
        )

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(LlmUsageEvent).where(LlmUsageEvent.request_id == "req_llm")
            )
        ).one()

    assert event.llm_call_id == "call_1"
    assert event.operation == "pdf_chat"
    assert event.input_tokens is None
    assert event.output_tokens is None
    assert event.cost_usd == Decimal("0.12345678")
    assert event.raw_usage_json == {"total_tokens": None}
    assert event.observability_metadata_json == {"safe": "metadata"}


async def test_observability_service_respects_db_logging_disabled(
    session_factory,
) -> None:
    service = ObservabilityService(
        session_factory,
        Settings(_env_file=None, db_logging_enabled=False),
    )

    await service.record_event(event_type="disabled", message="Ignored.")

    async with session_factory() as session:
        events = (await session.scalars(select(ObservabilityEvent))).all()

    assert events == []
