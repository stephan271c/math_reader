from __future__ import annotations

import asyncio
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import requests

from app.core.config import Settings, get_settings


class OcrRuntimeError(RuntimeError):
    pass


class OcrRuntimeManager:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    async def ensure_runtime_async(self) -> None:
        await asyncio.to_thread(self.ensure_runtime)

    def ensure_runtime(self) -> None:
        if not self.settings.ocr_enabled:
            return

        if self.settings.ocr_manage_container:
            if self._is_runtime_ready():
                return
            self._ensure_docker_available()
            self._ensure_image_available()
            self._ensure_container_running()

        self.wait_for_ready()

    def wait_for_ready(self) -> None:
        api_base = self._api_base_url
        models_url = f"{api_base}/v1/models"
        chat_url = f"{api_base}/v1/chat/completions"
        timeout_seconds = self.settings.ocr_startup_timeout_seconds
        poll_interval = self.settings.ocr_startup_poll_interval_seconds
        deadline = time.monotonic() + timeout_seconds
        last_error = "OCR service did not respond successfully."

        while time.monotonic() < deadline:
            ready, last_error = self._probe_ready(models_url, chat_url, post_timeout=30)
            if ready:
                return

            time.sleep(poll_interval)

        raise OcrRuntimeError(
            f"OCR runtime at {chat_url} was not ready within {timeout_seconds} seconds. "
            f"Last error: {last_error}"
        )

    def _is_runtime_ready(self) -> bool:
        api_base = self._api_base_url
        ready, _last_error = self._probe_ready(
            f"{api_base}/v1/models",
            f"{api_base}/v1/chat/completions",
            post_timeout=5,
        )
        return ready

    def _probe_ready(self, models_url: str, chat_url: str, *, post_timeout: int) -> tuple[bool, str]:
        model_name: str | None = None
        last_error = "OCR service did not respond successfully."
        try:
            response = requests.get(models_url, timeout=5)
            if response.status_code == 200:
                payload = response.json()
                model_name = self._extract_model_name(payload)
            else:
                last_error = f"{models_url} returned HTTP {response.status_code}"

            payload = {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "hello"}],
                    }
                ],
                "max_tokens": 10,
                "temperature": 0.1,
            }
            if model_name:
                payload["model"] = model_name

            response = requests.post(chat_url, json=payload, timeout=post_timeout)
            if response.status_code == 200:
                return True, last_error
            last_error = f"{chat_url} returned HTTP {response.status_code}: {response.text[:200]}"
        except requests.RequestException as exc:
            last_error = str(exc)
        return False, last_error

    @property
    def _api_base_url(self) -> str:
        return f"http://{self.settings.ocr_api_host}:{self.settings.ocr_api_port}"

    def _ensure_docker_available(self) -> None:
        self._run_command(["docker", "version"], error_prefix="Docker is required for OCR runtime management")

    def _ensure_image_available(self) -> None:
        image_name = self.settings.ocr_image_name
        result = subprocess.run(
            ["docker", "image", "inspect", image_name],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return

        script_path = self.settings.ocr_build_script_path
        if not script_path.exists():
            raise OcrRuntimeError(
                f"OCR Docker image '{image_name}' was not found and build script is missing: {script_path}"
            )

        self._run_command(
            ["bash", str(script_path)],
            error_prefix=f"Failed to build OCR Docker image '{image_name}'",
        )

    def _ensure_container_running(self) -> None:
        container_name = self.settings.ocr_container_name
        inspect = subprocess.run(
            ["docker", "container", "inspect", container_name],
            capture_output=True,
            text=True,
            check=False,
        )
        if inspect.returncode != 0:
            self._run_container()
            return

        container_info = json.loads(inspect.stdout)
        if not container_info:
            self._run_container()
            return

        info = container_info[0]
        if self._container_needs_recreate(info):
            self._remove_container(container_name)
            self._run_container()
            return

        state = info.get("State", {})
        if not state.get("Running"):
            self._run_command(
                ["docker", "start", container_name],
                error_prefix=f"Failed to start OCR container '{container_name}'",
            )

    def _run_container(self) -> None:
        settings = self.settings
        command = [
            "docker",
            "run",
            "-d",
            "--name",
            settings.ocr_container_name,
            "--restart",
            "unless-stopped",
            "--ipc=host",
            "-p",
            self._port_binding(),
            "-v",
            f"{settings.ocr_hf_cache_dir}:/root/.cache/huggingface",
            "-v",
            f"{settings.ocr_vllm_cache_dir}:/root/.cache/vllm",
            "-v",
            f"{settings.ocr_artifacts_mount_dir}:/data",
        ]
        if settings.ocr_docker_gpus:
            command.extend(["--gpus", settings.ocr_docker_gpus])
        if settings.ocr_hf_token:
            command.extend(["-e", f"HF_TOKEN={settings.ocr_hf_token}"])
        command.append(settings.ocr_image_name)
        self._run_command(
            command,
            error_prefix=f"Failed to run OCR container '{settings.ocr_container_name}'",
        )

    def _container_needs_recreate(self, container_info: dict[str, Any]) -> bool:
        if not self.settings.ocr_docker_gpus:
            return False
        return not self._has_gpu_device_request(container_info)

    def _remove_container(self, container_name: str) -> None:
        self._run_command(
            ["docker", "rm", "-f", container_name],
            error_prefix=f"Failed to remove stale OCR container '{container_name}'",
        )

    @staticmethod
    def _has_gpu_device_request(container_info: dict[str, Any]) -> bool:
        host_config = container_info.get("HostConfig", {})
        device_requests = host_config.get("DeviceRequests") or []
        for request in device_requests:
            capabilities = request.get("Capabilities") or []
            if any("gpu" in capability_set for capability_set in capabilities):
                return True
        return False

    def _port_binding(self) -> str:
        host = self.settings.ocr_api_host
        port = self.settings.ocr_api_port
        if host in {"localhost", "127.0.0.1"}:
            return f"127.0.0.1:{port}:8080"
        if host == "0.0.0.0":
            return f"{port}:8080"
        return f"{host}:{port}:8080"

    def _run_command(self, command: list[str], *, error_prefix: str) -> str:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "unknown error"
            raise OcrRuntimeError(f"{error_prefix}: {detail}")
        return result.stdout.strip()

    @staticmethod
    def _extract_model_name(payload: dict[str, Any]) -> str | None:
        data = payload.get("data")
        if not isinstance(data, list):
            return None
        for item in data:
            if isinstance(item, dict) and item.get("id"):
                return str(item["id"])
        return None
