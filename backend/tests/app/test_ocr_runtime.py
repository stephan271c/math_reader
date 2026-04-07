from __future__ import annotations

import subprocess

from app.core.config import Settings
from app.services.ocr_runtime import OcrRuntimeManager


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self) -> dict:
        return self._payload


def test_ocr_runtime_manager_builds_runs_and_waits(monkeypatch) -> None:
    commands: list[list[str]] = []

    def fake_run(command, capture_output=True, text=True, check=False):
        commands.append(command)
        if command[:2] == ["docker", "version"]:
            return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")
        if command[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="missing image")
        if command[0] == "bash":
            return subprocess.CompletedProcess(command, 0, stdout="built", stderr="")
        if command[:3] == ["docker", "container", "inspect"]:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="missing container")
        if command[:2] == ["docker", "run"]:
            return subprocess.CompletedProcess(command, 0, stdout="container-id", stderr="")
        raise AssertionError(f"Unexpected command: {command}")

    get_calls: list[str] = []
    post_calls: list[tuple[str, dict]] = []

    def fake_get(url: str, timeout: int):
        get_calls.append(url)
        return _FakeResponse(200, {"data": [{"id": "glm-ocr"}]})

    def fake_post(url: str, json: dict, timeout: int):
        post_calls.append((url, json))
        return _FakeResponse(200)

    monkeypatch.setattr("app.services.ocr_runtime.subprocess.run", fake_run)
    monkeypatch.setattr("app.services.ocr_runtime.requests.get", fake_get)
    monkeypatch.setattr("app.services.ocr_runtime.requests.post", fake_post)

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
    assert any(command[:2] == ["docker", "run"] for command in commands)
    assert get_calls == ["http://127.0.0.1:8080/v1/models"]
    assert post_calls[0][0] == "http://127.0.0.1:8080/v1/chat/completions"
    assert post_calls[0][1]["model"] == "glm-ocr"


def test_ocr_runtime_manager_starts_existing_stopped_container(monkeypatch) -> None:
    commands: list[list[str]] = []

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
                stdout='[{"State": {"Running": false}}]',
                stderr="",
            )
        if command[:2] == ["docker", "start"]:
            return subprocess.CompletedProcess(command, 0, stdout="started", stderr="")
        raise AssertionError(f"Unexpected command: {command}")

    monkeypatch.setattr("app.services.ocr_runtime.subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.services.ocr_runtime.requests.get",
        lambda url, timeout: _FakeResponse(200, {"data": [{"id": "glm-ocr"}]}),
    )
    monkeypatch.setattr(
        "app.services.ocr_runtime.requests.post",
        lambda url, json, timeout: _FakeResponse(200),
    )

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
