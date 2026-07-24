from __future__ import annotations

import subprocess

import pytest

from app.core.config import Settings
from app.ingestion.ocr_providers.glm_runtime import (
    GlmOcrDockerRuntime,
    GlmOcrRuntimeManager,
    GlmOcrRuntimeProbe,
)


class _FakeResponse:
    def __init__(
        self, status_code: int, payload: dict | None = None, text: str = ""
    ) -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self) -> dict:
        return self._payload


class _InvalidJsonResponse(_FakeResponse):
    def json(self) -> dict:
        raise ValueError("bad json")


class _FakeProbe:
    def __init__(self, events: list[str], *, ready: bool) -> None:
        self.events = events
        self.ready = ready

    def is_runtime_ready(self, *, verify_generation: bool) -> bool:
        self.events.append(f"probe:{verify_generation}")
        return self.ready

    def wait_for_ready(self, *, verify_generation: bool) -> None:
        self.events.append(f"wait:{verify_generation}")


class _FakeDockerRuntime:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def ensure_running(self) -> None:
        self.events.append("docker")


def _settings(**overrides) -> Settings:
    defaults = {
        "ocr_enabled": True,
        "ocr_manage_container": True,
        "ocr_image_name": "math-reader-glmocr",
        "ocr_container_name": "math-reader-glmocr",
        "ocr_api_host": "127.0.0.1",
        "ocr_api_port": 8080,
        "ocr_startup_timeout_seconds": 1,
        "ocr_startup_poll_interval_seconds": 0,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _fail_post(*args, **kwargs):
    raise AssertionError("readiness should not generate")


def _record_subprocess_run(monkeypatch, handler):
    commands: list[list[str]] = []

    def fake_run(command, capture_output=True, text=True, check=False):
        commands.append(command)
        result = handler(command)
        if result is None:
            raise AssertionError(f"Unexpected command: {command}")
        return result

    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.subprocess.run", fake_run
    )
    return commands


def test_ocr_runtime_manager_skips_all_work_when_ocr_disabled() -> None:
    events: list[str] = []
    manager = GlmOcrRuntimeManager(_settings(ocr_enabled=False))
    manager.probe = _FakeProbe(events, ready=False)
    manager.docker_runtime = _FakeDockerRuntime(events)

    manager.ensure_runtime()

    assert events == []


def test_ocr_runtime_manager_probes_before_docker_orchestration() -> None:
    events: list[str] = []
    manager = GlmOcrRuntimeManager(_settings())
    manager.probe = _FakeProbe(events, ready=False)
    manager.docker_runtime = _FakeDockerRuntime(events)

    manager.ensure_runtime(verify_generation=False)

    assert events == ["probe:False", "docker", "wait:False"]


def test_ocr_runtime_manager_skips_docker_when_fast_probe_is_ready() -> None:
    events: list[str] = []
    manager = GlmOcrRuntimeManager(_settings())
    manager.probe = _FakeProbe(events, ready=True)
    manager.docker_runtime = _FakeDockerRuntime(events)

    manager.ensure_runtime()

    assert events == ["probe:True"]


def test_ocr_runtime_manager_does_not_manage_container_when_disabled() -> None:
    events: list[str] = []
    manager = GlmOcrRuntimeManager(_settings(ocr_manage_container=False))
    manager.probe = _FakeProbe(events, ready=False)
    manager.docker_runtime = _FakeDockerRuntime(events)

    manager.ensure_runtime()

    assert events == ["wait:True"]


@pytest.mark.parametrize(
    ("failure", "expected_error"),
    [
        pytest.param(
            "health_non_200",
            "http://127.0.0.1:8080/health returned HTTP 503",
            id="health endpoint non-200 fails readiness",
        ),
        pytest.param(
            "models_non_200",
            "http://127.0.0.1:8080/v1/models returned HTTP 503",
            id="models endpoint non-200 fails readiness",
        ),
        pytest.param(
            "models_invalid_json",
            "http://127.0.0.1:8080/v1/models returned invalid JSON: bad json",
            id="models invalid json fails readiness",
        ),
        pytest.param(
            "models_missing_served_model",
            "http://127.0.0.1:8080/v1/models did not return a served model",
            id="models payload missing served model fails readiness",
        ),
    ],
)
def test_ocr_runtime_probe_reports_first_failed_readiness_stage(
    monkeypatch,
    failure: str,
    expected_error: str,
) -> None:
    """Readiness probes catch false-ready runtime diagnostics."""
    probe = GlmOcrRuntimeProbe(_settings())

    def fake_get(url: str, timeout: int):
        if failure == "health_non_200":
            return _FakeResponse(503)
        if url.endswith("/health"):
            return _FakeResponse(200)
        if failure == "models_non_200":
            return _FakeResponse(503)
        if failure == "models_invalid_json":
            return _InvalidJsonResponse(200)
        return _FakeResponse(200, {"data": [{"object": "model"}]})

    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.requests.get", fake_get
    )

    ready, error = probe._probe_ready(
        "http://127.0.0.1:8080/health",
        "http://127.0.0.1:8080/v1/models",
        "http://127.0.0.1:8080/v1/chat/completions",
        request_timeout=2,
        verify_generation=True,
    )

    assert not ready
    assert error == expected_error


def test_ocr_runtime_probe_can_skip_generation_probe(monkeypatch) -> None:
    probe = GlmOcrRuntimeProbe(_settings())

    def fake_get(url: str, timeout: int):
        if url.endswith("/health"):
            return _FakeResponse(200)
        return _FakeResponse(200, {"data": [{"id": "glm-ocr"}]})

    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.requests.get", fake_get
    )
    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.requests.post", _fail_post
    )

    assert probe.is_runtime_ready(verify_generation=False)


def test_ocr_runtime_generation_probe_can_be_explicitly_enabled(monkeypatch) -> None:
    probe = GlmOcrRuntimeProbe(_settings())
    post_calls: list[tuple[str, dict, int]] = []

    def fake_get(url: str, timeout: int):
        if url.endswith("/health"):
            return _FakeResponse(200)
        return _FakeResponse(200, {"data": [{"id": "glm-ocr"}]})

    def fake_post(url: str, *, json: dict, timeout: int):
        post_calls.append((url, json, timeout))
        return _FakeResponse(200)

    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.requests.get", fake_get
    )
    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm_runtime.requests.post", fake_post
    )

    assert probe.is_runtime_ready(verify_generation=True)
    assert len(post_calls) == 1
    url, payload, timeout = post_calls[0]
    assert url == "http://127.0.0.1:8080/v1/chat/completions"
    assert payload["model"] == "glm-ocr"
    assert payload["max_tokens"] == 1
    assert timeout == 30


def test_ocr_runtime_docker_builds_runs_and_preserves_port_and_gpu(
    monkeypatch,
) -> None:
    def handle_command(command):
        if command[:2] == ["docker", "version"]:
            return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")
        if command[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(
                command, 1, stdout="", stderr="missing image"
            )
        if command[0] == "bash":
            return subprocess.CompletedProcess(command, 0, stdout="built", stderr="")
        if command[:3] == ["docker", "container", "inspect"]:
            return subprocess.CompletedProcess(
                command, 1, stdout="", stderr="missing container"
            )
        if command[:2] == ["docker", "run"]:
            return subprocess.CompletedProcess(
                command, 0, stdout="container-id", stderr=""
            )

    commands = _record_subprocess_run(monkeypatch, handle_command)

    docker_runtime = GlmOcrDockerRuntime(_settings(ocr_api_host="localhost"))
    docker_runtime.ensure_running()

    assert ["docker", "version"] in commands
    run_command = next(
        command for command in commands if command[:2] == ["docker", "run"]
    )
    assert run_command[run_command.index("-p") + 1] == "127.0.0.1:8080:8080"
    assert run_command[run_command.index("--gpus") + 1] == "all"


def test_ocr_runtime_docker_recreates_existing_container_without_gpu(
    monkeypatch,
) -> None:
    def handle_command(command):
        if command[:2] == ["docker", "version"]:
            return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")
        if command[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(
                command, 0, stdout="current-image-id", stderr=""
            )
        if command[:3] == ["docker", "container", "inspect"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout='[{"Image": "current-image-id", "State": {"Running": false}, "HostConfig": {"DeviceRequests": null}}]',
                stderr="",
            )
        if command[:3] == ["docker", "rm", "-f"]:
            return subprocess.CompletedProcess(command, 0, stdout="removed", stderr="")
        if command[:2] == ["docker", "run"]:
            return subprocess.CompletedProcess(
                command, 0, stdout="container-id", stderr=""
            )

    commands = _record_subprocess_run(monkeypatch, handle_command)

    docker_runtime = GlmOcrDockerRuntime(_settings())
    docker_runtime.ensure_running()

    assert any(command[:3] == ["docker", "rm", "-f"] for command in commands)
    run_command = next(
        command for command in commands if command[:2] == ["docker", "run"]
    )
    assert run_command[run_command.index("--gpus") + 1] == "all"


def test_ocr_runtime_docker_starts_existing_stopped_container(monkeypatch) -> None:
    def handle_command(command):
        if command[:2] == ["docker", "version"]:
            return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")
        if command[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(command, 0, stdout="[]", stderr="")
        if command[:3] == ["docker", "container", "inspect"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout='[{"Image": "[]", "State": {"Running": false}, "HostConfig": {"DeviceRequests": [{"Capabilities": [["gpu"]]}]}}]',
                stderr="",
            )
        if command[:2] == ["docker", "start"]:
            return subprocess.CompletedProcess(command, 0, stdout="started", stderr="")

    commands = _record_subprocess_run(monkeypatch, handle_command)

    docker_runtime = GlmOcrDockerRuntime(_settings())
    docker_runtime.ensure_running()

    assert any(command[:2] == ["docker", "start"] for command in commands)


def test_ocr_runtime_docker_recreates_container_from_stale_image(monkeypatch) -> None:
    def handle_command(command):
        if command[:2] == ["docker", "version"]:
            return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")
        if command[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(
                command, 0, stdout="current-image-id", stderr=""
            )
        if command[:3] == ["docker", "container", "inspect"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout='[{"Image": "old-image-id", "State": {"Running": false}, "HostConfig": {"DeviceRequests": [{"Capabilities": [["gpu"]]}]}}]',
                stderr="",
            )
        if command[:3] == ["docker", "rm", "-f"]:
            return subprocess.CompletedProcess(command, 0, stdout="removed", stderr="")
        if command[:2] == ["docker", "run"]:
            return subprocess.CompletedProcess(
                command, 0, stdout="container-id", stderr=""
            )

    commands = _record_subprocess_run(monkeypatch, handle_command)

    docker_runtime = GlmOcrDockerRuntime(_settings())
    docker_runtime.ensure_running()

    assert any(command[:3] == ["docker", "rm", "-f"] for command in commands)
    assert any(command[:2] == ["docker", "run"] for command in commands)


def test_ocr_runtime_docker_port_bindings() -> None:
    assert (
        GlmOcrDockerRuntime(_settings(ocr_api_host="127.0.0.1"))._port_binding()
        == "127.0.0.1:8080:8080"
    )
    assert (
        GlmOcrDockerRuntime(_settings(ocr_api_host="localhost"))._port_binding()
        == "127.0.0.1:8080:8080"
    )
    assert (
        GlmOcrDockerRuntime(_settings(ocr_api_host="0.0.0.0"))._port_binding()
        == "8080:8080"
    )
    assert (
        GlmOcrDockerRuntime(_settings(ocr_api_host="192.168.1.10"))._port_binding()
        == "192.168.1.10:8080:8080"
    )
