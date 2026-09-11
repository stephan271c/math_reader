"""Readiness and Docker lifecycle for the self-hosted GLM-OCR provider."""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from typing import Any

import requests

from app.core.config import Settings


GLM_OCR_MODEL = "glm-ocr"


class GlmOcrRuntimeError(RuntimeError):
    pass


class GlmOcrRuntimeProbe:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def is_runtime_ready(self, *, verify_generation: bool) -> bool:
        ready, _last_error = self.check_ready(
            request_timeout=2,
            verify_generation=verify_generation,
        )
        return ready

    def check_ready(
        self,
        *,
        request_timeout: int,
        verify_generation: bool,
    ) -> tuple[bool, str]:
        api_base = self._api_base_url
        health_url = f"{api_base}/health"
        models_url = f"{api_base}/v1/models"
        chat_url = f"{api_base}/v1/chat/completions"
        try:
            health_response = requests.get(health_url, timeout=request_timeout)
            if health_response.status_code != 200:
                return (
                    False,
                    f"{health_url} returned HTTP {health_response.status_code}",
                )

            models_response = requests.get(models_url, timeout=request_timeout)
            if models_response.status_code != 200:
                return (
                    False,
                    f"{models_url} returned HTTP {models_response.status_code}",
                )

            model_names = self._served_model_names(models_response.json())
            if not model_names:
                return False, f"{models_url} did not return a served model"
            if GLM_OCR_MODEL not in model_names:
                raise GlmOcrRuntimeError(
                    f"OCR runtime at {api_base} does not serve the expected model "
                    f"'{GLM_OCR_MODEL}'."
                )

            if verify_generation:
                generation_ready, generation_error = self._probe_generation_ready(
                    chat_url,
                    model_name=GLM_OCR_MODEL,
                    request_timeout=30,
                )
                if not generation_ready:
                    return False, generation_error

            return True, "OCR service is ready."
        except requests.RequestException as exc:
            return False, str(exc)
        except ValueError as exc:
            return False, f"{models_url} returned invalid JSON: {exc}"

    @staticmethod
    def _probe_generation_ready(
        chat_url: str, *, model_name: str, request_timeout: int
    ) -> tuple[bool, str]:
        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "hello"}],
                }
            ],
            "max_tokens": 1,
            "temperature": 0.0,
        }
        try:
            response = requests.post(chat_url, json=payload, timeout=request_timeout)
            if response.status_code == 200:
                return True, "OCR model generation is ready."
            return (
                False,
                f"{chat_url} returned HTTP {response.status_code}: {response.text[:200]}",
            )
        except requests.RequestException as exc:
            return False, str(exc)

    @property
    def _api_base_url(self) -> str:
        return f"http://{self.settings.ocr_api_host}:{self.settings.ocr_api_port}"

    @staticmethod
    def _served_model_names(payload: object) -> list[str]:
        if not isinstance(payload, dict):
            return []
        data = payload.get("data")
        if not isinstance(data, list):
            return []
        return [
            item["id"]
            for item in data
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]
        ]


class GlmOcrDockerRuntime:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def ensure_running(self) -> None:
        self._ensure_docker_available()
        self._ensure_image_available()
        self._ensure_container_running()

    def raise_if_failed(self) -> None:
        """Stop a readiness wait when Docker reports a definite failure."""
        container_name = self.settings.ocr_container_name
        state = json.loads(
            self._run_command(
                [
                    "docker",
                    "container",
                    "inspect",
                    container_name,
                    "--format",
                    "{{json .State}}",
                ],
                error_prefix=f"Failed to inspect OCR container '{container_name}'",
            )
        )
        if state["OOMKilled"]:
            raise GlmOcrRuntimeError(
                f"OCR container '{container_name}' was killed because it ran out of memory."
            )
        if state["Status"] in {"exited", "dead"}:
            raise GlmOcrRuntimeError(
                f"OCR container '{container_name}' is {state['Status']} "
                f"(exit code {state['ExitCode']})."
            )

    def _ensure_docker_available(self) -> None:
        self._run_command(
            ["docker", "version"],
            error_prefix="Docker is required for OCR runtime management",
        )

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
            raise GlmOcrRuntimeError(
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
        if not self._container_uses_current_image(container_info):
            return True
        if not self.settings.ocr_docker_gpus:
            return False
        return not self._has_gpu_device_request(container_info)

    def _container_uses_current_image(self, container_info: dict[str, Any]) -> bool:
        result = subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                self.settings.ocr_image_name,
                "--format",
                "{{.Id}}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            return True
        current_image_id = result.stdout.strip()
        container_image_id = str(container_info.get("Image") or "").strip()
        return bool(current_image_id) and container_image_id == current_image_id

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
            raise GlmOcrRuntimeError(f"{error_prefix}: {detail}")
        return result.stdout.strip()


class GlmOcrRuntimeManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.probe = GlmOcrRuntimeProbe(self.settings)
        self.docker_runtime = GlmOcrDockerRuntime(self.settings)

    async def ensure_runtime_async(self, *, verify_generation: bool = True) -> None:
        await asyncio.to_thread(
            self.ensure_runtime, verify_generation=verify_generation
        )

    def ensure_runtime(self, *, verify_generation: bool = True) -> None:
        if not self.settings.ocr_enabled:
            return

        if self.settings.ocr_manage_container:
            if self.probe.is_runtime_ready(verify_generation=verify_generation):
                return
            self.docker_runtime.ensure_running()

        self.wait_for_ready(verify_generation=verify_generation)

    def wait_for_ready(self, *, verify_generation: bool = True) -> None:
        timeout_seconds = self.settings.ocr_startup_timeout_seconds
        poll_interval = self.settings.ocr_startup_poll_interval_seconds
        deadline = time.monotonic() + timeout_seconds
        last_error = "OCR service did not respond successfully."

        while time.monotonic() < deadline:
            ready, last_error = self.probe.check_ready(
                request_timeout=5,
                verify_generation=verify_generation,
            )
            if ready:
                return
            if self.settings.ocr_manage_container:
                self.docker_runtime.raise_if_failed()
            time.sleep(poll_interval)

        api_base = f"http://{self.settings.ocr_api_host}:{self.settings.ocr_api_port}"
        raise GlmOcrRuntimeError(
            f"OCR runtime at {api_base} was not ready within {timeout_seconds} seconds. "
            f"Last error: {last_error}"
        )
