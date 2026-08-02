from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from io import StringIO
import logging
from types import MappingProxyType
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import event as sqlalchemy_event, select
from sqlalchemy.exc import IntegrityError, OperationalError

from app.core.config import Settings
from app.observability.contracts import CorrelationSnapshot, DiagnosticEvent
import app.observability.diagnostics as diagnostics
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.logging import _HANDLER_MARKER, configure_logging
from app.observability.models import ObservabilityEvent
from app.projects.models import Project
from tests.app.observability.logging_helpers import capture_app_logger


class _DiagnosticStatus(StrEnum):
    COMPLETED = "completed"


def _event(**overrides: Any) -> DiagnosticEvent:
    values: dict[str, Any] = {
        "event_name": "document_pipeline.ocr.parse.completed",
        "message": "OCR parse completed.",
        "correlation": CorrelationSnapshot(
            request_id="req_diagnostic",
            document_id=uuid4(),
            pipeline_phase="ocr",
        ),
        "status": "completed",
        "duration_ms": 17,
        "fields": {"stage": "parse", "page_count": 3},
    }
    values.update(overrides)
    return DiagnosticEvent(**values)


async def test_diagnostic_event_is_visible_once_in_configured_output() -> None:
    configure_logging(Settings(_env_file=None))
    app_logger = logging.getLogger("app")
    handler = next(
        handler
        for handler in app_logger.handlers
        if getattr(handler, _HANDLER_MARKER, False)
    )
    assert isinstance(handler, logging.StreamHandler)
    original_stream = handler.stream
    output = StringIO()
    handler.setStream(output)
    event = _event()

    try:
        await DiagnosticRecorder(None, Settings(_env_file=None)).record(event)
    finally:
        handler.setStream(original_stream)

    rendered = output.getvalue()
    assert rendered.count("diagnostic={") == 1
    assert '"event":"document_pipeline.ocr.parse.completed"' in rendered
    assert '"status":"completed"' in rendered
    assert '"duration_ms":17' in rendered
    assert '"request_id":"req_diagnostic"' in rendered
    assert '"stage":"parse"' in rendered
    assert '"page_count":3' in rendered


async def test_disabled_persistence_does_no_database_work() -> None:
    class RejectSessionFactory:
        def __call__(self):
            raise AssertionError("session factory must not be called")

    await DiagnosticRecorder(
        RejectSessionFactory(),  # type: ignore[arg-type]
        Settings(_env_file=None),
    ).record(_event())


async def test_enabled_persistence_writes_same_event_intent(session_factory) -> None:
    event = _event(
        error_type="ExampleError",
        error_message="bounded failure",
        level="warning",
    )
    await DiagnosticRecorder(
        session_factory,
        Settings(_env_file=None, diagnostic_event_persistence_enabled=True),
    ).record(event)

    async with session_factory() as session:
        row = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.event_type == event.event_name
                )
            )
        ).one()

    assert row.level == "warning"
    assert row.message == event.message
    assert row.correlation_json == {
        "document_id": str(event.correlation.document_id),
        "pipeline_phase": "ocr",
        "request_id": event.correlation.request_id,
    }
    assert row.status == "completed"
    assert row.duration_ms == 17
    assert row.error_type == "ExampleError"
    assert row.error_message == "bounded failure"
    assert row.payload_json == event.fields


async def test_nested_mapping_fields_are_deeply_snapshotted_for_log_and_row(
    session_factory,
    caplog,
) -> None:
    mutable_samples = [{"index": 1, "matched": True}]
    mutable_counts = {"matched": 1, "skipped": 0}
    event = _event(
        fields=MappingProxyType(
            {
                "reconciliation": MappingProxyType(mutable_counts),
                "samples": mutable_samples,
            }
        )
    )

    mutable_counts["matched"] = 99
    mutable_samples[0]["index"] = 99
    mutable_samples.append({"index": 2, "matched": False})

    with capture_app_logger(caplog, logging.INFO, diagnostics.logger.name):
        await DiagnosticRecorder(
            session_factory,
            Settings(_env_file=None, diagnostic_event_persistence_enabled=True),
        ).record(event)

    assert isinstance(event.fields, dict)
    assert event.fields == {
        "reconciliation": {"matched": 1, "skipped": 0},
        "samples": [{"index": 1, "matched": True}],
    }
    diagnostic_log = next(
        record.getMessage()
        for record in caplog.records
        if record.name == diagnostics.logger.name
        and "document_pipeline.ocr.parse.completed" in record.getMessage()
    )
    assert '"matched":1' in diagnostic_log
    assert '"index":1' in diagnostic_log
    assert '"index":99' not in diagnostic_log

    async with session_factory() as session:
        row = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.event_type == event.event_name
                )
            )
        ).one()
    assert row.payload_json == event.fields


async def test_database_failure_is_logged_and_swallowed(caplog) -> None:
    class BrokenSessionFactory:
        def __call__(self):
            raise OperationalError("connect", {}, RuntimeError("unavailable"))

    with capture_app_logger(caplog, logging.WARNING, diagnostics.logger.name):
        await DiagnosticRecorder(
            BrokenSessionFactory(),  # type: ignore[arg-type]
            Settings(_env_file=None, diagnostic_event_persistence_enabled=True),
        ).record(_event())

    assert any(
        record.getMessage().startswith("Failed to persist diagnostic event")
        for record in caplog.records
    )


async def test_in_session_failure_does_not_poison_caller_transaction(
    session_factory,
) -> None:
    recorder = DiagnosticRecorder(
        session_factory,
        Settings(_env_file=None, diagnostic_event_persistence_enabled=True),
    )

    async with session_factory() as session:
        failed_once = False

        def fail_first_diagnostic_flush(sync_session, _context, _instances) -> None:
            nonlocal failed_once
            if not failed_once and any(
                isinstance(value, ObservabilityEvent) for value in sync_session.new
            ):
                failed_once = True
                raise OperationalError(
                    "insert diagnostic",
                    {},
                    RuntimeError("diagnostic insert unavailable"),
                )

        sqlalchemy_event.listen(
            session.sync_session,
            "before_flush",
            fail_first_diagnostic_flush,
        )
        try:
            async with session.begin():
                await recorder.record_in_session(session=session, event=_event())
                session.add(
                    ObservabilityEvent(
                        level="info",
                        event_type="caller.transaction.continued",
                        message="Caller transaction remained usable.",
                    )
                )
        finally:
            sqlalchemy_event.remove(
                session.sync_session,
                "before_flush",
                fail_first_diagnostic_flush,
            )

    async with session_factory() as session:
        assert (
            await session.scalar(
                select(ObservabilityEvent.event_type).where(
                    ObservabilityEvent.event_type == "caller.transaction.continued"
                )
            )
            == "caller.transaction.continued"
        )


async def test_in_session_caller_flush_failure_is_not_swallowed(
    session_factory,
    caplog,
) -> None:
    recorder = DiagnosticRecorder(
        session_factory,
        Settings(_env_file=None, diagnostic_event_persistence_enabled=True),
    )

    async with session_factory() as session:
        session.add(Project(name=None))  # type: ignore[arg-type]
        with (
            capture_app_logger(caplog, logging.WARNING, diagnostics.logger.name),
            pytest.raises(IntegrityError),
        ):
            await recorder.record_in_session(session=session, event=_event())

    assert not any(
        record.getMessage().startswith("Failed to persist diagnostic event")
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "fields",
    (
        {"identifier": uuid4()},
        {"cost": Decimal("0.01")},
        {"status": _DiagnosticStatus.COMPLETED},
        {"items": {"not", "json"}},
        {1: "non-string key"},
        {"nested": [{"valid": True}, object()]},
    ),
)
def test_diagnostic_event_rejects_non_json_fields(fields: dict[Any, Any]) -> None:
    with pytest.raises(TypeError, match="JSON-compatible|keys must be strings"):
        _event(fields=fields)


@pytest.mark.parametrize("value", (float("nan"), float("inf"), float("-inf")))
def test_diagnostic_event_rejects_non_finite_json_numbers(value: float) -> None:
    with pytest.raises(ValueError, match="finite JSON number"):
        _event(fields={"duration_ratio": value})


@pytest.mark.parametrize("error", (TypeError("mapping bug"), AssertionError("bug")))
async def test_internal_mapping_errors_propagate(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    def fail_mapping(*args: Any, **kwargs: Any) -> ObservabilityEvent:
        del args, kwargs
        raise error

    monkeypatch.setattr(diagnostics, "_event_row", fail_mapping)
    recorder = DiagnosticRecorder(
        None,
        Settings(_env_file=None, diagnostic_event_persistence_enabled=True),
    )

    with pytest.raises(type(error), match=str(error)):
        await recorder.record(_event())
