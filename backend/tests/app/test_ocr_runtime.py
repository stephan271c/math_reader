from __future__ import annotations

import subprocess

import requests

from app.core.config import Settings
from app.ingestion.runtime import OcrRuntimeManager


class _FakeResponse:
    def __init__(
        self, status_code: int, payload: dict | None = None, text: str = ""
    ) -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self) -> dict:
        return self._payload


def _ok_post(url: str, json: dict, timeout: int):
    return _FakeResponse(200)


def _fail_post(*args, **kwargs):
    raise AssertionError("readiness should not generate")


def test_ocr_runtime_manager_builds_runs_and_waits(monkeypatch) -> None:
    commands: list[list[str]] = []

    def fake_run(command, capture_output=True, text=True, check=False):
        commands.append(command)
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
        raise AssertionError(f"Unexpected command: {command}")

    get_calls: list[str] = []

    def fake_get(url: str, timeout: int):
        get_calls.append(url)
        if len(get_calls) == 1:
            raise requests.ConnectionError("not running yet")
        if url.endswith("/health"):
            return _FakeResponse(200)
        return _FakeResponse(200, {"data": [{"id": "glm-ocr"}]})

    monkeypatch.setattr("app.ingestion.runtime.subprocess.run", fake_run)
    monkeypatch.setattr("app.ingestion.runtime.requests.get", fake_get)
    monkeypatch.setattr("app.ingestion.runtime.requests.post", _ok_post)

    manager = OcrRuntimeManager(
        Settings(
            ocr_enabled=True,
            ocr_manage_container=True,
            ocr_image_name="math-reader-glmocr",
            ocr_container_name="math-reader-glmocr",
            ocr_api_host="127.0.0.1",
            ocr_api_port=8080,
            ocr_startup_timeout_seconds=1,
            ocr_startup_poll_interval_seconds=0,
        )
    )

    manager.ensure_runtime()

    assert ["docker", "version"] in commands
    run_command = next(
        command for command in commands if command[:2] == ["docker", "run"]
    )
    assert "--gpus" in run_command
    assert run_command[run_command.index("--gpus") + 1] == "all"
    assert get_calls == [
        "http://127.0.0.1:8080/health",
        "http://127.0.0.1:8080/health",
        "http://127.0.0.1:8080/v1/models",
    ]


def test_ocr_runtime_manager_starts_existing_stopped_container(monkeypatch) -> None:
    commands: list[list[str]] = []
    get_calls = 0

    def fake_run(command, capture_output=True, text=True, check=False):
        commands.append(command)
        if command[:2] == ["docker", "version"]:
            return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")
        if command[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(command, 0, stdout="[]", stderr="")
        if command[:3] == ["docker", "container", "inspect"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout='[{"State": {"Running": false}, "HostConfig": {"DeviceRequests": [{"Capabilities": [["gpu"]]}]}}]',
                stderr="",
            )
        if command[:2] == ["docker", "start"]:
            return subprocess.CompletedProcess(command, 0, stdout="started", stderr="")
        raise AssertionError(f"Unexpected command: {command}")

    def raise_once_then_ready():
        nonlocal get_calls
        get_calls += 1
        if get_calls == 1:
            raise requests.ConnectionError("not running yet")
        return _FakeResponse(200, {"data": [{"id": "glm-ocr"}]})

    monkeypatch.setattr("app.ingestion.runtime.subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.ingestion.runtime.requests.get",
        lambda url, timeout: raise_once_then_ready(),
    )
    monkeypatch.setattr("app.ingestion.runtime.requests.post", _ok_post)

    manager = OcrRuntimeManager(
        Settings(
            ocr_enabled=True,
            ocr_manage_container=True,
            ocr_container_name="math-reader-glmocr",
            ocr_startup_timeout_seconds=1,
            ocr_startup_poll_interval_seconds=0,
        )
    )

    manager.ensure_runtime()

    assert any(command[:2] == ["docker", "start"] for command in commands)


def test_ocr_runtime_manager_recreates_existing_container_without_gpu(
    monkeypatch,
) -> None:
    commands: list[list[str]] = []
    get_calls = 0

    def fake_run(command, capture_output=True, text=True, check=False):
        commands.append(command)
        if command[:2] == ["docker", "version"]:
            return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")
        if command[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(command, 0, stdout="[]", stderr="")
        if command[:3] == ["docker", "container", "inspect"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout='[{"State": {"Running": false}, "HostConfig": {"DeviceRequests": null}}]',
                stderr="",
            )
        if command[:3] == ["docker", "rm", "-f"]:
            return subprocess.CompletedProcess(command, 0, stdout="removed", stderr="")
        if command[:2] == ["docker", "run"]:
            return subprocess.CompletedProcess(
                command, 0, stdout="container-id", stderr=""
            )
        raise AssertionError(f"Unexpected command: {command}")

    def raise_once_then_ready():
        nonlocal get_calls
        get_calls += 1
        if get_calls == 1:
            raise requests.ConnectionError("not running yet")
        return _FakeResponse(200, {"data": [{"id": "glm-ocr"}]})

    monkeypatch.setattr("app.ingestion.runtime.subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.ingestion.runtime.requests.get",
        lambda url, timeout: raise_once_then_ready(),
    )
    monkeypatch.setattr("app.ingestion.runtime.requests.post", _ok_post)

    manager = OcrRuntimeManager(
        Settings(
            ocr_enabled=True,
            ocr_manage_container=True,
            ocr_container_name="math-reader-glmocr",
            ocr_startup_timeout_seconds=1,
            ocr_startup_poll_interval_seconds=0,
        )
    )

    manager.ensure_runtime()

    assert any(command[:3] == ["docker", "rm", "-f"] for command in commands)
    run_command = next(
        command for command in commands if command[:2] == ["docker", "run"]
    )
    assert run_command[run_command.index("--gpus") + 1] == "all"


def test_ocr_runtime_manager_reuses_ready_runtime_before_managing_container(
    monkeypatch,
) -> None:
    commands: list[list[str]] = []

    def fake_run(command, capture_output=True, text=True, check=False):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr("app.ingestion.runtime.subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.ingestion.runtime.requests.get",
        lambda url, timeout: _FakeResponse(200, {"data": [{"id": "glm-ocr"}]}),
    )
    monkeypatch.setattr("app.ingestion.runtime.requests.post", _ok_post)

    manager = OcrRuntimeManager(
        Settings(
            ocr_enabled=True,
            ocr_manage_container=True,
            ocr_startup_timeout_seconds=1,
            ocr_startup_poll_interval_seconds=0,
        )
    )

    manager.ensure_runtime()

    assert commands == []


def test_ocr_runtime_manager_can_skip_generation_probe_for_app_startup(
    monkeypatch,
) -> None:
    commands: list[list[str]] = []

    def fake_run(command, capture_output=True, text=True, check=False):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr("app.ingestion.runtime.subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.ingestion.runtime.requests.get",
        lambda url, timeout: _FakeResponse(200, {"data": [{"id": "glm-ocr"}]}),
    )
    monkeypatch.setattr("app.ingestion.runtime.requests.post", _fail_post)

    manager = OcrRuntimeManager(
        Settings(
            ocr_enabled=True,
            ocr_manage_container=True,
            ocr_startup_timeout_seconds=1,
            ocr_startup_poll_interval_seconds=0,
        )
    )

    manager.ensure_runtime(verify_generation=False)

    assert commands == []
