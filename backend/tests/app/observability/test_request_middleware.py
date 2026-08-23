from __future__ import annotations

import logging

from fastapi import Response
from httpx import ASGITransport, AsyncClient
import pytest

from app.core.config import PipelineDiagnosticDetail
from tests.app.observability.logging_helpers import capture_app_logger


@pytest.mark.parametrize("diagnostic_detail", tuple(PipelineDiagnosticDetail))
async def test_normal_request_has_timing_header_and_debug_log(
    app, client, caplog, diagnostic_detail: PipelineDiagnosticDetail
) -> None:
    app.state.settings.pipeline_diagnostic_detail = diagnostic_detail

    @app.get("/observability-ok")
    async def observability_ok() -> dict[str, bool]:
        return {"ok": True}

    with capture_app_logger(caplog, logging.DEBUG, "app.observability.middleware"):
        response = await client.get(
            "/observability-ok", headers={"X-Request-ID": "req_existing"}
        )

    assert response.status_code == 200
    assert response.headers["x-request-id"] == "req_existing"
    assert int(response.headers["x-process-time-ms"]) >= 0
    assert any(
        record.getMessage().startswith("HTTP request completed")
        for record in caplog.records
    )


async def test_slow_request_emits_one_safe_structured_log(app, client, caplog) -> None:
    app.state.settings.slow_request_threshold_ms = 0

    @app.get("/observability-slow")
    async def observability_slow() -> Response:
        return Response(status_code=204)

    with capture_app_logger(caplog, logging.WARNING, "app.observability.diagnostics"):
        response = await client.get(
            "/observability-slow", headers={"X-Request-ID": "req_slow"}
        )

    assert response.status_code == 204
    logs = [
        record.getMessage()
        for record in caplog.records
        if "diagnostic=" in record.getMessage()
    ]
    assert len(logs) == 1
    assert '"event":"http.request"' in logs[0]
    assert '"outcome":"204"' in logs[0]
    assert '"request_id":"req_slow"' in logs[0]
    assert "route_path" not in logs[0]


async def test_failed_request_diagnostic_excludes_exception_message(
    app, caplog
) -> None:
    app.state.settings.slow_request_threshold_ms = 60_000

    @app.get("/observability-unhandled")
    async def observability_unhandled() -> None:
        raise RuntimeError("provider secret leaked")

    with capture_app_logger(caplog, logging.ERROR, "app"):
        async with AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://testserver",
        ) as client:
            response = await client.get(
                "/observability-unhandled",
                headers={"X-Request-ID": "req_failed"},
            )

    assert response.status_code == 500
    diagnostic = next(
        record
        for record in caplog.records
        if record.name == "app.observability.diagnostics"
    )
    assert diagnostic.exc_info is None
    assert '"error_code":"RuntimeError"' in diagnostic.getMessage()
    assert "provider secret leaked" not in diagnostic.getMessage()


async def test_slow_request_survives_missing_diagnostic_recorder(app, client) -> None:
    app.state.settings.slow_request_threshold_ms = 0
    delattr(app.state, "diagnostic_recorder")

    @app.get("/observability-missing-service")
    async def observability_missing_service() -> Response:
        return Response(status_code=204)

    response = await client.get("/observability-missing-service")
    assert response.status_code == 204


async def test_returned_5xx_emits_error_diagnostic(app, client, caplog) -> None:
    app.state.settings.slow_request_threshold_ms = 60_000

    @app.get("/observability-returned-5xx")
    async def observability_returned_5xx() -> Response:
        return Response(status_code=500)

    with capture_app_logger(caplog, logging.ERROR, "app.observability.diagnostics"):
        response = await client.get(
            "/observability-returned-5xx",
            headers={"X-Request-ID": "req_returned_5xx"},
        )

    assert response.status_code == 500
    logs = [record for record in caplog.records if "diagnostic=" in record.getMessage()]
    assert len(logs) == 1
    assert logs[0].levelno == logging.ERROR
    assert '"outcome":"500"' in logs[0].getMessage()


async def test_failed_slow_request_uses_error_severity(app, caplog) -> None:
    app.state.settings.slow_request_threshold_ms = 0

    @app.get("/observability-failed-slow")
    async def observability_failed_slow() -> None:
        raise RuntimeError("private failure")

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
    logs = [record for record in caplog.records if "diagnostic=" in record.getMessage()]
    assert len(logs) == 1
    assert logs[0].levelno == logging.ERROR
    assert "private failure" not in logs[0].getMessage()


async def test_slow_request_survives_invalid_diagnostic_recorder(app, client) -> None:
    app.state.settings.slow_request_threshold_ms = 0
    app.state.diagnostic_recorder = object()

    @app.get("/observability-invalid-service")
    async def observability_invalid_service() -> Response:
        return Response(status_code=204)

    response = await client.get("/observability-invalid-service")
    assert response.status_code == 204


async def test_failed_request_preserves_original_error_without_recorder(app) -> None:
    app.state.settings.slow_request_threshold_ms = 60_000
    delattr(app.state, "diagnostic_recorder")

    @app.get("/observability-failed-missing-service")
    async def observability_failed_missing_service() -> None:
        raise RuntimeError("route failure")

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=True),
        base_url="http://testserver",
    ) as client:
        with pytest.raises(RuntimeError, match="route failure"):
            await client.get("/observability-failed-missing-service")


async def test_slow_request_survives_event_construction_failure(
    app, client, monkeypatch
) -> None:
    app.state.settings.slow_request_threshold_ms = 0

    @app.get("/observability-invalid-event")
    async def observability_invalid_event() -> Response:
        return Response(status_code=204)

    def fail_event_construction(**_kwargs):
        raise ValueError("private event failure")

    monkeypatch.setattr(
        "app.observability.middleware.DiagnosticEvent", fail_event_construction
    )
    response = await client.get("/observability-invalid-event")
    assert response.status_code == 204


@pytest.mark.parametrize(
    "secret",
    (
        "private prompt with spaces and api_key=sentinel",
        "sk_live_opaque_secret_sentinel",
    ),
)
async def test_unsafe_client_request_id_is_replaced_before_logging(
    app, client, caplog, secret: str
) -> None:
    app.state.settings.slow_request_threshold_ms = 0

    @app.get("/observability-unsafe-request-id")
    async def observability_unsafe_request_id() -> Response:
        return Response(status_code=204)

    with capture_app_logger(caplog, logging.INFO, "app"):
        response = await client.get(
            "/observability-unsafe-request-id",
            headers={"X-Request-ID": secret},
        )

    request_id = response.headers["x-request-id"]
    assert request_id.startswith("req_")
    assert request_id != secret
    assert secret not in caplog.text


async def test_normal_request_does_not_require_diagnostic_recorder(app, client) -> None:
    app.state.settings.slow_request_threshold_ms = 60_000
    delattr(app.state, "diagnostic_recorder")

    @app.get("/observability-fast-missing-service")
    async def observability_fast_missing_service() -> Response:
        return Response(status_code=204)

    response = await client.get("/observability-fast-missing-service")
    assert response.status_code == 204
