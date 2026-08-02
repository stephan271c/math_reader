from __future__ import annotations

import logging

from fastapi import Response
from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy import select

from app.core.config import PipelineDiagnosticDetail
from app.observability.models import ObservabilityEvent
from tests.app.observability.logging_helpers import capture_app_logger


async def test_standard_normal_request_has_no_timing_header_or_info_log(
    app,
    client,
    caplog,
) -> None:
    @app.get("/observability-ok")
    async def observability_ok() -> dict[str, bool]:
        return {"ok": True}

    with capture_app_logger(caplog, logging.INFO, "app.observability.middleware"):
        response = await client.get(
            "/observability-ok",
            headers={"X-Request-ID": "req_existing"},
        )

    assert response.status_code == 200
    assert response.headers["x-request-id"] == "req_existing"
    assert "x-process-time-ms" not in response.headers

    records = [
        record
        for record in caplog.records
        if record.name == "app.observability.middleware"
        and record.message.startswith("HTTP request completed")
    ]
    assert records == []


async def test_verbose_normal_request_returns_timing_header_and_info_log(
    app,
    client,
    caplog,
) -> None:
    app.state.settings.pipeline_diagnostic_detail = PipelineDiagnosticDetail.VERBOSE

    @app.get("/observability-verbose-ok")
    async def observability_verbose_ok() -> dict[str, bool]:
        return {"ok": True}

    with capture_app_logger(caplog, logging.INFO, "app.observability.middleware"):
        response = await client.get(
            "/observability-verbose-ok",
            headers={"X-Request-ID": "req_verbose"},
        )

    assert response.status_code == 200
    assert int(response.headers["x-process-time-ms"]) >= 0
    records = [
        record
        for record in caplog.records
        if record.name == "app.observability.middleware"
        and record.message.startswith("HTTP request completed")
    ]
    assert len(records) == 1
    assert records[0].request_id == "req_verbose"


async def test_off_request_bypasses_timer_service_header_and_log(
    app,
    client,
    caplog,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app.state.settings.pipeline_diagnostic_detail = PipelineDiagnosticDetail.OFF
    delattr(app.state, "diagnostic_recorder")

    def fail_timer() -> float:
        raise AssertionError("timer must not run")

    monkeypatch.setattr("app.observability.middleware.perf_counter", fail_timer)

    @app.get("/observability-off")
    async def observability_off() -> dict[str, bool]:
        return {"ok": True}

    with capture_app_logger(caplog, logging.INFO, "app.observability.middleware"):
        response = await client.get(
            "/observability-off",
            headers={"X-Request-ID": "req_off"},
        )

    assert response.status_code == 200
    assert "x-process-time-ms" not in response.headers
    assert not [
        record
        for record in caplog.records
        if record.name == "app.observability.middleware"
        and record.message.startswith("HTTP request completed")
    ]


async def test_slow_request_writes_observability_event(
    app,
    client,
    session_factory,
) -> None:
    app.state.settings.slow_request_threshold_ms = 0
    app.state.settings.diagnostic_event_persistence_enabled = True

    @app.get("/observability-slow")
    async def observability_slow() -> Response:
        return Response(status_code=204)

    response = await client.get(
        "/observability-slow",
        headers={"X-Request-ID": "req_slow"},
    )

    assert response.status_code == 204
    assert "x-process-time-ms" not in response.headers
    async with session_factory() as session:
        event = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.correlation_json["request_id"].as_string()
                    == "req_slow"
                )
            )
        ).one()

    assert event.event_type == "http.request"
    assert event.level == "warning"
    assert event.status == "204"
    assert event.duration_ms is not None
    assert event.payload_json["slow"] is True
    assert event.payload_json["failed"] is False


async def test_failed_request_writes_observability_event_and_error_envelope(
    app,
    session_factory,
) -> None:
    app.state.settings.slow_request_threshold_ms = 60_000
    app.state.settings.diagnostic_event_persistence_enabled = True

    @app.get("/observability-unhandled")
    async def observability_unhandled() -> None:
        raise RuntimeError("provider secret leaked")

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://testserver",
    ) as client:
        response = await client.get(
            "/observability-unhandled",
            headers={"X-Request-ID": "req_failed"},
        )

    assert response.status_code == 500
    assert "x-process-time-ms" not in response.headers
    payload = response.json()
    assert payload["error"]["request_id"] == "req_failed"
    assert "provider secret leaked" not in response.text

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.correlation_json["request_id"].as_string()
                    == "req_failed"
                )
            )
        ).one()

    assert event.event_type == "http.request"
    assert event.level == "error"
    assert event.status == "500"
    assert event.payload_json["failed"] is True
    assert event.error_message is None
    assert event.payload_json["route_path"] == "/observability-unhandled"
    assert "path" not in event.payload_json
    assert "client_host" not in event.payload_json
    assert "provider secret leaked" not in repr(event.payload_json)


async def test_failed_slow_request_uses_error_severity(
    app,
    session_factory,
    caplog,
) -> None:
    app.state.settings.slow_request_threshold_ms = 0
    app.state.settings.diagnostic_event_persistence_enabled = True

    @app.get("/observability-failed-slow")
    async def observability_failed_slow() -> None:
        raise RuntimeError("slow failure")

    with capture_app_logger(caplog, logging.ERROR, "app.observability.diagnostics"):
        async with AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://testserver",
        ) as client:
            response = await client.get(
                "/observability-failed-slow",
                headers={"X-Request-ID": "req_failed_slow"},
            )

    assert response.status_code == 500
    records = [
        record
        for record in caplog.records
        if record.name == "app.observability.diagnostics"
        and "diagnostic=" in record.getMessage()
    ]
    assert len(records) == 1
    assert records[0].levelno == logging.ERROR

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.correlation_json["request_id"].as_string()
                    == "req_failed_slow"
                )
            )
        ).one()

    assert event.level == "error"
    assert event.status == "500"
    assert event.payload_json["failed"] is True
    assert event.payload_json["slow"] is True


async def test_slow_request_requires_diagnostic_recorder(app, client) -> None:
    app.state.settings.slow_request_threshold_ms = 0
    delattr(app.state, "diagnostic_recorder")

    @app.get("/observability-slow-missing-service")
    async def observability_slow_missing_service() -> Response:
        return Response(status_code=204)

    with pytest.raises(RuntimeError, match="diagnostic_recorder"):
        await client.get(
            "/observability-slow-missing-service",
            headers={"X-Request-ID": "req_slow_missing_service"},
        )


async def test_slow_request_requires_valid_diagnostic_recorder(app, client) -> None:
    app.state.settings.slow_request_threshold_ms = 0
    app.state.diagnostic_recorder = object()

    @app.get("/observability-slow-invalid-service")
    async def observability_slow_invalid_service() -> Response:
        return Response(status_code=204)

    with pytest.raises(RuntimeError, match="diagnostic_recorder"):
        await client.get(
            "/observability-slow-invalid-service",
            headers={"X-Request-ID": "req_slow_invalid_service"},
        )


async def test_failed_request_requires_diagnostic_recorder(app) -> None:
    app.state.settings.slow_request_threshold_ms = 60_000
    delattr(app.state, "diagnostic_recorder")

    @app.get("/observability-failed-missing-service")
    async def observability_failed_missing_service() -> None:
        raise RuntimeError("route failure")

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=True),
        base_url="http://testserver",
    ) as client:
        with pytest.raises(RuntimeError, match="diagnostic_recorder"):
            await client.get(
                "/observability-failed-missing-service",
                headers={"X-Request-ID": "req_failed_missing_service"},
            )


async def test_normal_request_does_not_require_diagnostic_recorder(
    app,
    client,
) -> None:
    app.state.settings.slow_request_threshold_ms = 60_000
    delattr(app.state, "diagnostic_recorder")

    @app.get("/observability-fast-missing-service")
    async def observability_fast_missing_service() -> Response:
        return Response(status_code=204)

    response = await client.get(
        "/observability-fast-missing-service",
        headers={"X-Request-ID": "req_fast_missing_service"},
    )

    assert response.status_code == 204
    assert "x-process-time-ms" not in response.headers
