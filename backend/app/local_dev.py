"""Provider-aware, cross-platform local development launcher.

Shell entry points delegate here so OCR selection, Compose scope, startup
ordering, and exact child-process ownership have one implementation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform as platform_module
import shutil
import signal
import subprocess
import sys
import time
from types import FrameType
from typing import Any, Literal, Protocol, cast
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from dotenv import dotenv_values

from project_paths import WORKSPACE_ROOT

from app.settings.ocr import (
    OCR_BOOT_PREFERENCE_ENV,
    OcrConfigRepository,
    OcrConfigurationError,
    OcrPreference,
    serialize_ocr_boot_preference,
)


ProviderName = Literal["glmocr", "mineru"]


class LocalDevError(RuntimeError):
    """Local startup could not satisfy its supported runtime contract."""


class LaunchCommandError(LocalDevError):
    """A required child command returned a nonzero status."""

    def __init__(self, command: Command, returncode: int) -> None:
        self.command = command
        self.returncode = returncode
        super().__init__(
            f"Command failed with exit code {returncode}: {' '.join(command.argv)}"
        )


class CleanupError(LocalDevError):
    """Best-effort cleanup failed for one or more owned resources."""

    def __init__(self, errors: list[Exception]) -> None:
        self.errors = tuple(errors)
        details = "; ".join(str(error) for error in errors)
        super().__init__(f"Cleanup encountered errors: {details}")


class LauncherInterrupted(BaseException):
    """Signal-derived launcher exit that still requires owned cleanup."""

    def __init__(self, exit_code: int) -> None:
        self.exit_code = exit_code


class LauncherInterruptState:
    """Translate the first signal into an exit and ignore signals during cleanup."""

    def __init__(self) -> None:
        self.exit_code: int | None = None
        self._cleanup_started = False

    def handle_signal(self, signum: int, _frame: FrameType | None = None) -> None:
        if self.exit_code is None:
            self.exit_code = 128 + signum
        if self._cleanup_started:
            return
        raise LauncherInterrupted(self.exit_code)

    def begin_cleanup(self) -> None:
        """Make all later signals state-only so cleanup can finish."""

        self._cleanup_started = True


@dataclass(frozen=True, slots=True)
class Command:
    """One path-safe subprocess invocation."""

    argv: tuple[str, ...]
    cwd: Path
    env: dict[str, str] | None = None


@dataclass(frozen=True, slots=True)
class LaunchPlan:
    """Pure command and environment policy for one selected OCR boot."""

    provider: ProviderName
    native_windows: bool
    wsl: bool
    keep_compose: bool
    infrastructure_timeout_seconds: float
    glm_timeout_seconds: float
    glm_poll_interval_seconds: float
    backend_timeout_seconds: float
    frontend_timeout_seconds: float
    shutdown_timeout_seconds: float
    stop_stale_glm: Command | None
    start_infrastructure: Command
    postgres_ready: Command
    redis_ready: Command
    migrate: Command
    worker: Command
    backend: Command
    frontend: Command
    cleanup_compose: Command
    glm_health_url: str
    glm_models_url: str
    backend_ready_url: str
    frontend_ready_url: str


class ChildProcess(Protocol):
    pid: int
    returncode: int | None

    def poll(self) -> int | None: ...

    def send_signal(self, sig: int) -> None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    def wait(self, timeout: float | None = None) -> int: ...


@dataclass(slots=True)
class ManagedChild:
    """One direct child and the process group created for it."""

    name: str
    process: ChildProcess
    native_windows: bool
    termination_requested: bool = False

    def request_termination(self) -> None:
        if self.termination_requested or self.process.poll() is not None:
            return
        self.termination_requested = True
        if self.native_windows:
            ctrl_break = getattr(signal, "CTRL_BREAK_EVENT", None)
            if ctrl_break is not None:
                self.process.send_signal(ctrl_break)
            else:
                self.process.terminate()
            return
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return

    def force_kill(self) -> None:
        if self.process.poll() is not None:
            return
        if not self.native_windows:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            return

        try:
            result = subprocess.run(
                ("taskkill", "/PID", str(self.process.pid), "/T", "/F"),
                check=False,
                capture_output=True,
                text=True,
                creationflags=0x00000200,
            )
        except FileNotFoundError:
            result = None
        if result is None or (result.returncode != 0 and self.process.poll() is None):
            try:
                self.process.kill()
            except ProcessLookupError:
                return


def _environment_float(
    environment: Mapping[str, str],
    name: str,
    default: float,
) -> float:
    raw = environment.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise LocalDevError(f"{name} must be a positive number.") from exc
    if value <= 0:
        raise LocalDevError(f"{name} must be a positive number.")
    return value


def _environment_flag(environment: Mapping[str, str], name: str) -> bool:
    return environment.get(name, "0").strip().lower() in {"1", "true", "yes"}


def build_launch_plan(
    preference: OcrPreference,
    *,
    root: Path = WORKSPACE_ROOT,
    platform_name: str | None = None,
    platform_release: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> LaunchPlan:
    """Build commands without executing Docker, Celery, or application processes."""

    environment = dict(os.environ if environ is None else environ)
    resolved_platform = platform_name or sys.platform
    resolved_release = platform_release or platform_module.release()
    native_windows = resolved_platform == "win32" or resolved_platform.startswith(
        "cygwin"
    )
    wsl = resolved_platform.startswith("linux") and "microsoft" in (
        resolved_release.lower()
    )
    if preference.provider == "glmocr" and resolved_platform == "darwin":
        raise LocalDevError(
            "GLM-OCR's current Docker Compose service requires the NVIDIA runtime "
            "and is not supported on macOS. Select MinerU in OCR settings and "
            "restart Math Reader."
        )

    root = root.resolve()
    backend_dir = root / "backend"
    frontend_dir = root / "frontend"
    compose_base = (
        "docker",
        "compose",
        "--project-directory",
        str(root),
        "--file",
        str(root / "compose.yaml"),
    )
    compose_profile = (*compose_base, "--profile", "glmocr")

    # Orphan removal is restricted to this repository's Compose project. It
    # retires a worker container created by the former Compose-owned topology.
    if preference.provider == "glmocr":
        stop_stale_glm = None
        start_infrastructure = Command(
            (
                *compose_profile,
                "up",
                "-d",
                "--remove-orphans",
                "postgres",
                "redis",
                "ocr",
            ),
            root,
        )
        cleanup_compose = Command((*compose_profile, "down"), root)
    else:
        stop_stale_glm = Command((*compose_profile, "stop", "ocr"), root)
        start_infrastructure = Command(
            (
                *compose_base,
                "up",
                "-d",
                "--remove-orphans",
                "postgres",
                "redis",
            ),
            root,
        )
        cleanup_compose = Command((*compose_base, "down"), root)

    serialized_preference = serialize_ocr_boot_preference(preference)
    host_environment = environment.copy()
    host_environment.update(
        {
            OCR_BOOT_PREFERENCE_ENV: serialized_preference,
            "DATABASE_URL": (
                "postgresql+asyncpg://postgres:postgres@localhost:5433/math_reader"
            ),
            "SYNC_DATABASE_URL": (
                "postgresql+psycopg://postgres:postgres@localhost:5433/math_reader"
            ),
            "REDIS_URL": "redis://localhost:6380/0",
            "CELERY_BROKER_URL": "redis://localhost:6380/0",
            "OCR_API_HOST": "127.0.0.1",
            "OCR_API_PORT": "8080",
            "OCR_MANAGE_CONTAINER": "false",
        }
    )
    worker_environment = host_environment.copy()
    worker_defaults = {
        "OCR_ENABLED": "true",
        "STATEMENT_TASK_SOFT_TIME_LIMIT_SECONDS": "18000",
        "STATEMENT_TASK_TIME_LIMIT_SECONDS": "18300",
        "APP_EXTRACTION_CONCURRENCY": "2",
        "APP_EXTRACTION_DELAY_SECONDS": "15",
        "APP_EXTRACTION_DELAY_AFTER_REQUEST": "5",
    }
    configured_worker_names = {name.upper() for name in environment}
    configured_worker_names.update(
        name.upper() for name in dotenv_values(root / ".env", encoding="utf-8")
    )
    for name, value in worker_defaults.items():
        if name not in configured_worker_names:
            worker_environment[name] = value

    backend_port = environment.get("BACKEND_PORT", "8000")
    frontend_port = environment.get("FRONTEND_PORT", "3000")
    frontend_host = environment.get("FRONTEND_HOST", "127.0.0.1")
    frontend_environment = environment.copy()
    frontend_environment["NEXT_PUBLIC_API_URL"] = environment.get(
        "NEXT_PUBLIC_API_URL",
        f"http://localhost:{backend_port}",
    )

    worker_argv = [
        "uv",
        "run",
        "celery",
        "-A",
        "app.celery_app",
        "worker",
        "--loglevel=info",
        "--queues=math_reader.ocr",
    ]
    if native_windows:
        worker_argv.extend(["--pool=solo", "--concurrency=1"])
    else:
        worker_argv.append("--concurrency=2")

    return LaunchPlan(
        provider=preference.provider,
        native_windows=native_windows,
        wsl=wsl,
        keep_compose=_environment_flag(environment, "DEV_KEEP_COMPOSE"),
        infrastructure_timeout_seconds=_environment_float(
            environment,
            "DEV_INFRASTRUCTURE_STARTUP_TIMEOUT_SECONDS",
            180.0,
        ),
        glm_timeout_seconds=_environment_float(
            environment,
            "OCR_STARTUP_TIMEOUT_SECONDS",
            300.0,
        ),
        glm_poll_interval_seconds=_environment_float(
            environment,
            "OCR_STARTUP_POLL_INTERVAL_SECONDS",
            2.0,
        ),
        backend_timeout_seconds=_environment_float(
            environment,
            "BACKEND_STARTUP_TIMEOUT_SECONDS",
            360.0,
        ),
        frontend_timeout_seconds=_environment_float(
            environment,
            "FRONTEND_STARTUP_TIMEOUT_SECONDS",
            180.0,
        ),
        shutdown_timeout_seconds=_environment_float(
            environment,
            "DEV_CHILD_SHUTDOWN_TIMEOUT_SECONDS",
            10.0,
        ),
        stop_stale_glm=stop_stale_glm,
        start_infrastructure=start_infrastructure,
        postgres_ready=Command(
            (
                *compose_base,
                "exec",
                "-T",
                "postgres",
                "pg_isready",
                "-U",
                "postgres",
                "-d",
                "math_reader",
            ),
            root,
        ),
        redis_ready=Command(
            (*compose_base, "exec", "-T", "redis", "redis-cli", "ping"),
            root,
        ),
        migrate=Command((*compose_base, "run", "--rm", "migrate"), root),
        worker=Command(tuple(worker_argv), backend_dir, worker_environment),
        backend=Command(
            (
                "uv",
                "run",
                "uvicorn",
                "app.main:app",
                "--reload",
                "--port",
                backend_port,
            ),
            backend_dir,
            host_environment,
        ),
        frontend=Command(
            ("pnpm", "dev", "-H", frontend_host, "-p", frontend_port),
            frontend_dir,
            frontend_environment,
        ),
        cleanup_compose=cleanup_compose,
        glm_health_url="http://127.0.0.1:8080/health",
        glm_models_url="http://127.0.0.1:8080/v1/models",
        backend_ready_url=f"http://127.0.0.1:{backend_port}/docs",
        frontend_ready_url=f"http://{frontend_host}:{frontend_port}",
    )


class LocalDevLauncher:
    """Execute one launch plan and retain ownership through complete cleanup."""

    def __init__(
        self,
        plan: LaunchPlan,
        *,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        interruptions: LauncherInterruptState | None = None,
    ) -> None:
        self.plan = plan
        self._sleep = sleep
        self._monotonic = monotonic
        self._interruptions = interruptions or LauncherInterruptState()
        self._children: list[ManagedChild] = []
        self._compose_owned = False
        self._cleanup_complete = False

    def run(self) -> int:
        try:
            self.start()
            returncode = self.wait()
        finally:
            self._interruptions.begin_cleanup()
            self.cleanup()
        return self._interruptions.exit_code or returncode

    def start(self) -> None:
        self._require_commands()
        if self.plan.native_windows:
            self._log(
                "Native Windows Celery is a best-effort development path using "
                "the solo pool. WSL2 is the supported Windows route."
            )
        elif self.plan.wsl:
            self._log("WSL2 detected; using the supported Linux worker path.")

        if self.plan.stop_stale_glm is not None:
            self._log("Stopping any previously selected GLM-OCR service...")
            self._execute(self.plan.stop_stale_glm)

        self._log("Starting Docker Compose infrastructure...")
        self._compose_owned = True
        self._execute(self.plan.start_infrastructure)
        self._wait_for_infrastructure()

        if self.plan.provider == "glmocr":
            self._log("Waiting for selected GLM-OCR service...")
            self._wait_for_glm()

        self._log("Applying fresh backend migrations...")
        self._execute(self.plan.migrate)

        self._start_and_register_child("Celery worker", self.plan.worker)
        self._start_and_register_child("backend", self.plan.backend)
        self._start_and_register_child("frontend", self.plan.frontend)
        self._wait_for_http(
            "backend",
            self.plan.backend_ready_url,
            self.plan.backend_timeout_seconds,
        )
        self._wait_for_http(
            "frontend",
            self.plan.frontend_ready_url,
            self.plan.frontend_timeout_seconds,
        )
        self._log(
            f"Ready: frontend {self.plan.frontend_ready_url}, "
            f"backend {self.plan.backend_ready_url}."
        )
        self._log("Press Ctrl+C to stop.")

    def wait(self) -> int:
        while True:
            for child in self._children:
                returncode = child.process.poll()
                if returncode is not None:
                    self._log(f"{child.name} exited with status {returncode}.")
                    return returncode if returncode != 0 else 1
            self._sleep(0.25)

    def cleanup(self) -> None:
        self._interruptions.begin_cleanup()
        if self._cleanup_complete:
            return
        errors: list[Exception] = []
        if self._children:
            self._log("Stopping launcher-owned host processes...")
            for child in reversed(self._children):
                try:
                    child.request_termination()
                except Exception as exc:
                    errors.append(exc)

            deadline = self._monotonic() + self.plan.shutdown_timeout_seconds
            while self._monotonic() < deadline:
                if not any(child.process.poll() is None for child in self._children):
                    break
                self._sleep(0.05)

            for child in reversed(self._children):
                if child.process.poll() is None:
                    self._log(f"Force-stopping uncooperative {child.name}...")
                    try:
                        child.force_kill()
                    except Exception as exc:
                        errors.append(exc)

            post_kill_deadline = self._monotonic() + min(
                self.plan.shutdown_timeout_seconds,
                2.0,
            )
            unsettled: list[ManagedChild] = []
            for child in reversed(self._children):
                remaining = max(0.0, post_kill_deadline - self._monotonic())
                try:
                    child.process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    errors.append(
                        LocalDevError(
                            f"Launcher-owned {child.name} process did not stop and "
                            "reap after force-kill escalation."
                        )
                    )
                    unsettled.append(child)
                except Exception as exc:
                    errors.append(exc)
                    unsettled.append(child)
            self._children = list(reversed(unsettled))

        if self._compose_owned:
            if self.plan.keep_compose:
                self._log(
                    "Leaving Docker Compose services running (DEV_KEEP_COMPOSE=1)."
                )
                self._compose_owned = False
            else:
                self._log("Stopping launcher-owned Docker Compose services...")
                try:
                    result = self._execute(
                        self.plan.cleanup_compose,
                        check=False,
                        isolate_process_group=True,
                    )
                    if result.returncode != 0:
                        errors.append(
                            LaunchCommandError(
                                self.plan.cleanup_compose,
                                result.returncode,
                            )
                        )
                except Exception as exc:
                    errors.append(exc)
                self._compose_owned = False

        self._cleanup_complete = not self._children and not self._compose_owned
        if errors:
            raise CleanupError(errors)

    def _require_commands(self) -> None:
        for command in ("docker", "pnpm", "uv"):
            if shutil.which(command) is None:
                raise LocalDevError(f"Missing required command: {command}")

    def _wait_for_infrastructure(self) -> None:
        deadline = self._monotonic() + self.plan.infrastructure_timeout_seconds
        while self._monotonic() < deadline:
            postgres = self._execute(
                self.plan.postgres_ready,
                check=False,
                capture_output=True,
            )
            redis = self._execute(
                self.plan.redis_ready,
                check=False,
                capture_output=True,
            )
            if postgres.returncode == 0 and (
                redis.returncode == 0 and redis.stdout.strip() == "PONG"
            ):
                return
            self._sleep(1.0)
        raise LocalDevError(
            "PostgreSQL and Redis were not ready within "
            f"{self.plan.infrastructure_timeout_seconds:g} seconds."
        )

    def _wait_for_glm(self) -> None:
        deadline = self._monotonic() + self.plan.glm_timeout_seconds
        last_error = "GLM-OCR did not respond successfully."
        while self._monotonic() < deadline:
            ready, last_error = self._probe_glm_once()
            if ready:
                return
            self._sleep(self.plan.glm_poll_interval_seconds)
        raise LocalDevError(
            "GLM-OCR at http://127.0.0.1:8080 was not ready within "
            f"{self.plan.glm_timeout_seconds:g} seconds. Last error: {last_error}"
        )

    def _probe_glm_once(self) -> tuple[bool, str]:
        try:
            with urlopen(self.plan.glm_health_url, timeout=5) as health_response:
                if health_response.status != 200:
                    return (
                        False,
                        f"{self.plan.glm_health_url} returned HTTP "
                        f"{health_response.status}",
                    )
            with urlopen(self.plan.glm_models_url, timeout=5) as models_response:
                if models_response.status != 200:
                    return (
                        False,
                        f"{self.plan.glm_models_url} returned HTTP "
                        f"{models_response.status}",
                    )
                payload = json.load(models_response)
        except (HTTPError, URLError, OSError, ValueError) as exc:
            return False, str(exc)

        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or not any(
            isinstance(item, dict) and item.get("id") for item in data
        ):
            return False, f"{self.plan.glm_models_url} returned no served model"
        return True, "GLM-OCR is ready."

    def _wait_for_http(self, name: str, url: str, timeout_seconds: float) -> None:
        deadline = self._monotonic() + timeout_seconds
        last_error = f"{name} did not respond successfully."
        while self._monotonic() < deadline:
            self._raise_if_child_exited()
            try:
                with urlopen(url, timeout=2) as response:
                    if 200 <= response.status < 400:
                        return
                    last_error = f"{url} returned HTTP {response.status}"
            except (HTTPError, URLError, OSError) as exc:
                last_error = str(exc)
            self._sleep(1.0)
        raise LocalDevError(
            f"{name.capitalize()} was not ready within {timeout_seconds:g} seconds. "
            f"Last error: {last_error}"
        )

    def _raise_if_child_exited(self) -> None:
        for child in self._children:
            returncode = child.process.poll()
            if returncode is not None:
                raise LaunchCommandError(
                    Command((child.name,), WORKSPACE_ROOT),
                    returncode if returncode != 0 else 1,
                )

    def _start_child(self, name: str, command: Command) -> ManagedChild:
        self._log(f"Starting {name}...")
        if self.plan.native_windows:
            process = subprocess.Popen(
                command.argv,
                cwd=command.cwd,
                env=command.env,
                creationflags=0x00000200,  # CREATE_NEW_PROCESS_GROUP on Windows.
            )
        else:
            process = subprocess.Popen(
                command.argv,
                cwd=command.cwd,
                env=command.env,
                start_new_session=True,
            )
        return ManagedChild(name, process, self.plan.native_windows)

    def _start_and_register_child(self, name: str, command: Command) -> None:
        self._children.append(self._start_child(name, command))

    @staticmethod
    def _execute(
        command: Command,
        *,
        check: bool = True,
        capture_output: bool = False,
        isolate_process_group: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        if isolate_process_group and os.name == "nt":
            result = subprocess.run(
                command.argv,
                cwd=command.cwd,
                env=command.env,
                check=False,
                capture_output=capture_output,
                text=True,
                creationflags=0x00000200,
            )
        else:
            result = subprocess.run(
                command.argv,
                cwd=command.cwd,
                env=command.env,
                check=False,
                capture_output=capture_output,
                text=True,
                start_new_session=isolate_process_group,
            )
        if check and result.returncode != 0:
            raise LaunchCommandError(command, result.returncode)
        return result

    @staticmethod
    def _log(message: str) -> None:
        print(f"[dev] {message}", flush=True)


def _install_signal_handlers(
    interruptions: LauncherInterruptState,
) -> dict[int, object]:
    previous: dict[int, object] = {}

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous[signum] = signal.getsignal(signum)
        signal.signal(signum, interruptions.handle_signal)
    return previous


def _restore_signal_handlers(previous: Mapping[int, object]) -> None:
    for signum, handler in previous.items():
        signal.signal(signum, cast(Any, handler))


def main() -> int:
    interruptions = LauncherInterruptState()
    previous_handlers = _install_signal_handlers(interruptions)
    try:
        repository = OcrConfigRepository()
        preference = repository.read()
        plan = build_launch_plan(preference)
        return LocalDevLauncher(plan, interruptions=interruptions).run()
    except LauncherInterrupted as exc:
        return exc.exit_code
    except (LocalDevError, OcrConfigurationError) as exc:
        print(f"[dev] {exc}", file=sys.stderr)
        if isinstance(exc, LaunchCommandError):
            return exc.returncode
        return 1
    finally:
        _restore_signal_handlers(previous_handlers)


if __name__ == "__main__":
    raise SystemExit(main())
