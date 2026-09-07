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
    assert '"error_type":"RuntimeError"' in diagnostic.getMessage()
    assert "provider secret leaked" not in diagnostic.getMessage()


@pytest.mark.parametrize("recorder", (None, object()))
async def test_invalid_diagnostic_recorder_fails_before_domain_execution(
    app, recorder
) -> None:
    app.state.settings.slow_request_threshold_ms = 0
    if recorder is None:
        delattr(app.state, "diagnostic_recorder")
    else:
        app.state.diagnostic_recorder = recorder
    domain_executed = False

    @app.get("/observability-invalid-service")
    async def observability_invalid_service() -> Response:
        nonlocal domain_executed
        domain_executed = True
        return Response(status_code=204)

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=True),
        base_url="http://testserver",
    ) as client:
        with pytest.raises(
            RuntimeError, match="FastAPI app state is missing diagnostic_recorder"
        ):
            await client.get("/observability-invalid-service")

    assert domain_executed is False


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


async def test_sink_failure_does_not_replace_successful_response(
    app, client, monkeypatch
) -> None:
    app.state.settings.slow_request_threshold_ms = 0

    @app.get("/observability-invalid-event")
    async def observability_invalid_event() -> Response:
        return Response(status_code=204)

    def fail_log(*_args, **_kwargs) -> None:
        raise RuntimeError("sink failure")

    monkeypatch.setattr("app.observability.diagnostics._log_event", fail_log)
    response = await client.get("/observability-invalid-event")
    assert response.status_code == 204


async def test_sink_failure_does_not_replace_original_domain_exception(
    app, monkeypatch
) -> None:
    app.state.settings.slow_request_threshold_ms = 60_000

    @app.get("/observability-domain-failure")
    async def observability_domain_failure() -> None:
        raise ValueError("original domain failure")

    def fail_log(*_args, **_kwargs) -> None:
        raise RuntimeError("sink failure")

    monkeypatch.setattr("app.observability.diagnostics._log_event", fail_log)
    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=True),
        base_url="http://testserver",
    ) as client:
        with pytest.raises(ValueError, match="original domain failure"):
            await client.get("/observability-domain-failure")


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
