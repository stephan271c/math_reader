from __future__ import annotations

import json
import subprocess

import pytest
import requests

from app.core.config import Settings
from app.ingestion.ocr_providers.glm_runtime import (
    GlmOcrRuntimeError,
    GlmOcrRuntimeManager,
)


def _response(status: int, payload: object = None) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(payload).encode()
    return response


def _unexpected_call(*args, **kwargs):
    raise AssertionError("Unexpected Docker, generation, or sleep operation")


def test_wrong_model_fails_without_waiting_and_retry_rechecks_server(monkeypatch):
    manager = GlmOcrRuntimeManager(Settings(_env_file=None))
    model_names = ["another-model"]

    def get(url, **kwargs):
        return _response(
            200,
            {"data": [{"id": name} for name in model_names]}
            if url.endswith("/v1/models")
            else None,
        )

    monkeypatch.setattr("app.ingestion.ocr_providers.glm_runtime.requests.get", get)
    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.requests.post", _unexpected_call
    )
    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.subprocess.run", _unexpected_call
    )
    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.time.sleep", _unexpected_call
    )

    with pytest.raises(GlmOcrRuntimeError, match="expected model 'glm-ocr'"):
        manager.ensure_runtime(verify_generation=False)

    # The expected model need not be first, and a prior failure is not cached.
    model_names.append("glm-ocr")
    manager.ensure_runtime(verify_generation=False)


@pytest.mark.parametrize(
    ("status", "oom_killed", "exit_code", "message"),
    [
        ("exited", False, 1, "is exited (exit code 1)"),
        ("exited", False, 0, "is exited (exit code 0)"),
        ("dead", False, 137, "is dead (exit code 137)"),
        ("restarting", True, 137, "ran out of memory"),
    ],
)
def test_container_failure_stops_startup_wait_and_retry_can_start_again(
    monkeypatch, status, oom_killed, exit_code, message
):
    settings = Settings(_env_file=None, ocr_docker_gpus=None)
    manager = GlmOcrRuntimeManager(settings)
    starts = 0

    def get(url, **kwargs):
        if starts < 2:
            raise requests.ConnectionError("OCR is not listening")
        return _response(200, {"data": [{"id": "glm-ocr"}]})

    def run(command, **kwargs):
        nonlocal starts
        if command == ["docker", "version"]:
            output = "Docker is available"
        elif command[:3] == ["docker", "image", "inspect"]:
            output = "current-image"
        elif command == ["docker", "start", settings.ocr_container_name]:
            starts += 1
            output = "container-id"
        elif command == ["docker", "container", "inspect", settings.ocr_container_name]:
            output = json.dumps(
                [{"Image": "current-image", "State": {"Running": False}}]
            )
        elif command == [
            "docker",
            "container",
            "inspect",
            settings.ocr_container_name,
            "--format",
            "{{json .State}}",
        ]:
            output = json.dumps(
                {
                    "Status": status,
                    "OOMKilled": oom_killed,
                    "ExitCode": exit_code,
                }
            )
        else:
            raise AssertionError(f"Unexpected Docker command: {command}")
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr("app.ingestion.ocr_providers.glm_runtime.requests.get", get)
    monkeypatch.setattr("app.ingestion.ocr_providers.glm_runtime.subprocess.run", run)
    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.requests.post", _unexpected_call
    )
    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.time.sleep", _unexpected_call
    )

    with pytest.raises(GlmOcrRuntimeError) as failure:
        manager.ensure_runtime(verify_generation=False)
    assert message in str(failure.value)
    assert starts == 1

    manager.ensure_runtime(verify_generation=False)
    assert starts == 2


@pytest.mark.parametrize("container_status", ["running", "restarting", None])
def test_startup_waits_for_warmup_and_leaves_unmanaged_services_alone(
    monkeypatch, container_status
):
    settings = Settings(
        _env_file=None,
        ocr_manage_container=container_status is not None,
    )
    manager = GlmOcrRuntimeManager(settings)
    sleeps = []
    inspections = []

    def get(url, **kwargs):
        if not sleeps:
            return _response(503)
        return _response(200, {"data": [{"id": "glm-ocr"}]})

    def run(command, **kwargs):
        assert container_status is not None, "Unmanaged service must not use Docker"
        inspections.append(command)
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=json.dumps(
                {
                    "Status": container_status,
                    "OOMKilled": False,
                    "ExitCode": 0,
                }
            ),
            stderr="",
        )

    monkeypatch.setattr("app.ingestion.ocr_providers.glm_runtime.requests.get", get)
    monkeypatch.setattr("app.ingestion.ocr_providers.glm_runtime.subprocess.run", run)
    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.time.sleep", sleeps.append
    )

    manager.wait_for_ready(verify_generation=False)

    assert sleeps == [settings.ocr_startup_poll_interval_seconds]
    assert len(inspections) == (1 if container_status is not None else 0)


def test_running_container_that_never_serves_ocr_still_hits_startup_timeout(
    monkeypatch,
):
    settings = Settings(_env_file=None, ocr_startup_timeout_seconds=1)
    manager = GlmOcrRuntimeManager(settings)
    times = iter([0.0, 0.0, 1.0])
    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.time.monotonic", lambda: next(times)
    )
    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.time.sleep", lambda seconds: None
    )
    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.requests.get",
        lambda *args, **kwargs: _response(503),
    )
    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.subprocess.run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command,
            0,
            stdout=json.dumps({"Status": "running", "OOMKilled": False, "ExitCode": 0}),
            stderr="",
        ),
    )

    with pytest.raises(GlmOcrRuntimeError, match="not ready within 1 seconds"):
        manager.wait_for_ready(verify_generation=False)
