"""Provider-aware POSIX local development launcher.

The shell entry point delegates here so OCR selection, Compose scope, startup
ordering, and exact child process-group ownership have one implementation.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import FrameType
from typing import Any, BinaryIO, Literal, Protocol, cast
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from dotenv import dotenv_values

from app.external_sources.task_names import EXTERNAL_SOURCE_DISPATCH_TASK_NAME
from app.local_dev_logs import (
    ChildOutputCapture,
    LocalDevLogError,
    LocalDevLogRun,
    is_valid_run_id,
)
from app.observability.logging import DEV_LOG_COMPONENT_ENV, DEV_RUN_ID_ENV
from app.settings.application_preferences import (
    OCR_BOOT_PREFERENCE_ENV,
    VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV,
    ApplicationPreferencesError,
    ApplicationPreferencesRepository,
    OcrPreference,
    VectorEmbeddingPreference,
    resolve_application_preferences_path,
    serialize_ocr_boot_preference,
    serialize_vector_embedding_boot_preference,
)
from app.settings.vector_embedding_runtime import resolve_vector_embedding_device


ProviderName = Literal["glmocr", "mineru"]
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_CHILD_LOG_COMPONENTS = {
    "external-source worker": "external-source-worker",
    "Celery worker": "celery-worker",
    "backend": "backend",
    "frontend": "frontend",
}
_SYNCHRONOUS_CAPTURE_EOF_TIMEOUT_SECONDS = 1.0
_SYNCHRONOUS_CAPTURE_RETIRE_TIMEOUT_SECONDS = 1.0
_SYNCHRONOUS_PROCESS_ABORT_TIMEOUT_SECONDS = 5.0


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
    """Cleanup failed for one or more launcher-owned resources."""

    def __init__(self, errors: list[Exception]) -> None:
        self.errors = tuple(errors)
        details = "; ".join(str(error) for error in errors)
        super().__init__(f"Cleanup encountered errors: {details}")


class LauncherInterrupted(BaseException):
    """Signal-derived launcher exit that still requires owned cleanup."""

    def __init__(self, exit_code: int) -> None:
        self.exit_code = exit_code


class LauncherInterruptState:
    """Translate the first signal without interrupting ownership transitions."""

    def __init__(self) -> None:
        self.exit_code: int | None = None
        self._cleanup_started = False
        self._spawn_registration_active = False
        self._deferred_interruption = False

    def handle_signal(self, signum: int, _frame: FrameType | None = None) -> None:
        if self.exit_code is not None:
            return
        self.exit_code = 128 + signum
        if self._cleanup_started:
            return
        if self._spawn_registration_active:
            self._deferred_interruption = True
            return
        raise LauncherInterrupted(self.exit_code)

    @contextmanager
    def defer_during_spawn_registration(self):
        """Replay a pending interruption after exact ownership is registered."""

        if self._spawn_registration_active:
            raise RuntimeError("Spawn-registration signal deferral cannot be nested.")
        self._spawn_registration_active = True
        try:
            yield
        finally:
            self._spawn_registration_active = False
            if self._deferred_interruption and not self._cleanup_started:
                self._deferred_interruption = False
                assert self.exit_code is not None
                raise LauncherInterrupted(self.exit_code)

    def begin_cleanup(self) -> None:
        """Make later signals state-only so cleanup can finish."""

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
    external_source_dispatch: Command
    frontend_build: Command | None
    worker: Command
    external_source_worker: Command
    backend: Command
    frontend: Command
    cleanup_compose: Command
    glm_health_url: str
    glm_models_url: str
    backend_ready_url: str
    frontend_ready_url: str


@dataclass(frozen=True, slots=True)
class ManagedChild:
    """One direct child and the exact POSIX process group created for it."""

    name: str
    process: subprocess.Popen[bytes]
    process_group_id: int


class LauncherClock(Protocol):
    """Time port used by readiness and shutdown deadlines."""

    def monotonic(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


class LauncherExecutor(Protocol):
    """Synchronous command execution and tool-discovery port."""

    def require_commands(self, commands: tuple[str, ...]) -> None: ...

    def execute(
        self,
        command: Command,
        *,
        check: bool = True,
        capture_output: bool = False,
        isolate_process_group: bool = False,
    ) -> subprocess.CompletedProcess[str]: ...


class LauncherProcessPort(Protocol):
    """Owned child-process and process-group lifecycle port."""

    def start(self, name: str, command: Command) -> ManagedChild: ...

    def poll(self, child: ManagedChild) -> int | None: ...

    def group_is_alive(self, child: ManagedChild) -> bool: ...

    def request_termination(self, child: ManagedChild) -> None: ...

    def force_kill(self, child: ManagedChild) -> None: ...

    def wait(self, child: ManagedChild, timeout: float) -> None: ...

    def finalize_output(self, child: ManagedChild, timeout: float) -> None: ...


class LauncherReadinessPort(Protocol):
    """HTTP readiness port; tests provide deterministic response sequences."""

    def status(self, url: str, *, timeout: float) -> int: ...

    def json(self, url: str, *, timeout: float) -> object: ...


@dataclass(frozen=True, slots=True)
class LauncherRuntimePorts:
    """Coherent runtime dependencies for one launcher execution."""

    executor: LauncherExecutor
    processes: LauncherProcessPort
    readiness: LauncherReadinessPort
    clock: LauncherClock
    interruptions: LauncherInterruptState


class SystemLauncherClock:
    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


class SystemLauncherExecutor:
    def __init__(
        self,
        logs: LocalDevLogRun | None = None,
        *,
        capture_eof_timeout_seconds: float = (_SYNCHRONOUS_CAPTURE_EOF_TIMEOUT_SECONDS),
        capture_retire_timeout_seconds: float = (
            _SYNCHRONOUS_CAPTURE_RETIRE_TIMEOUT_SECONDS
        ),
    ) -> None:
        if capture_eof_timeout_seconds < 0:
            raise ValueError("capture_eof_timeout_seconds must be non-negative.")
        if capture_retire_timeout_seconds <= 0:
            raise ValueError("capture_retire_timeout_seconds must be positive.")
        self._logs = logs
        self._capture_eof_timeout_seconds = capture_eof_timeout_seconds
        self._capture_retire_timeout_seconds = capture_retire_timeout_seconds

    def require_commands(self, commands: tuple[str, ...]) -> None:
        for command in commands:
            if shutil.which(command) is None:
                raise LocalDevError(f"Missing required command: {command}")

    def execute(
        self,
        command: Command,
        *,
        check: bool = True,
        capture_output: bool = False,
        isolate_process_group: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        if self._logs is not None and not capture_output:
            return self._execute_with_log_capture(
                command,
                check=check,
                isolate_process_group=isolate_process_group,
            )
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

    def _execute_with_log_capture(
        self,
        command: Command,
        *,
        check: bool,
        isolate_process_group: bool,
    ) -> subprocess.CompletedProcess[str]:
        assert self._logs is not None
        process = subprocess.Popen(
            command.argv,
            cwd=command.cwd,
            env=command.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=isolate_process_group,
        )
        assert process.stdout is not None
        assert process.stderr is not None
        try:
            capture = self._logs.capture_child(
                "launcher",
                stdout_pipe=cast(BinaryIO, process.stdout),
                stderr_pipe=cast(BinaryIO, process.stderr),
            )
        except Exception as exc:
            observed_returncode = self._settle_aborted_process(
                process,
                isolate_process_group=isolate_process_group,
            )
            if observed_returncode not in (None, 0):
                raise LaunchCommandError(command, observed_returncode) from exc
            raise
        except BaseException:
            self._settle_aborted_process(
                process,
                isolate_process_group=isolate_process_group,
            )
            raise

        try:
            returncode = process.wait()
        except BaseException:
            self._settle_aborted_process(
                process,
                isolate_process_group=isolate_process_group,
            )
            try:
                capture.retire(self._capture_retire_timeout_seconds)
            except BaseException:
                pass
            raise

        try:
            capture.finalize(self._capture_eof_timeout_seconds)
        except Exception as exc:
            try:
                capture.retire(self._capture_retire_timeout_seconds)
            except Exception as retire_exc:
                if returncode != 0:
                    raise LaunchCommandError(command, returncode) from retire_exc
                raise LocalDevLogError(
                    f"{exc}; output retirement also failed: {retire_exc}"
                ) from retire_exc
            except BaseException:
                try:
                    capture.retire(self._capture_retire_timeout_seconds)
                except BaseException:
                    pass
                raise
            self._logs.write_launcher_best_effort(
                f"Synchronous command output capture failed: {type(exc).__name__}",
                error=True,
                timeout=self._capture_retire_timeout_seconds,
            )
        except BaseException:
            try:
                capture.retire(self._capture_retire_timeout_seconds)
            except BaseException:
                pass
            raise

        result = subprocess.CompletedProcess[str](command.argv, returncode)
        if check and result.returncode != 0:
            raise LaunchCommandError(command, result.returncode)
        return result

    @staticmethod
    def _settle_aborted_process(
        process: subprocess.Popen[bytes],
        *,
        isolate_process_group: bool,
    ) -> int | None:
        """Bound and settle one synchronous process whose capture cannot continue."""

        control_flow: BaseException | None = None
        try:
            observed_returncode = process.poll()
        except Exception:
            observed_returncode = None
        except BaseException as exc:
            observed_returncode = None
            control_flow = exc
        try:
            if isolate_process_group:
                os.killpg(process.pid, signal.SIGKILL)
            elif observed_returncode is None:
                process.kill()
        except OSError:
            pass
        except BaseException as exc:
            control_flow = control_flow or exc
        try:
            settled_returncode = process.wait(
                timeout=_SYNCHRONOUS_PROCESS_ABORT_TIMEOUT_SECONDS
            )
            # The root may have settled naturally after the initial poll but
            # before cleanup delivered SIGKILL. Preserve that exact status.
            if observed_returncode is None and settled_returncode != -signal.SIGKILL:
                observed_returncode = settled_returncode
        except Exception:
            pass
        except BaseException as exc:
            control_flow = control_flow or exc
        for pipe in (process.stdout, process.stderr):
            if pipe is None:
                continue
            try:
                pipe.close()
            except Exception:
                pass
            except BaseException as exc:
                control_flow = control_flow or exc
        if control_flow is not None:
            raise control_flow
        return observed_returncode


class SystemLauncherProcessPort:
    def __init__(self, logs: LocalDevLogRun | None = None) -> None:
        self._logs = logs
        self._captures: dict[int, ChildOutputCapture] = {}

    def start(self, name: str, command: Command) -> ManagedChild:
        process = subprocess.Popen(
            command.argv,
            cwd=command.cwd,
            env=command.env,
            start_new_session=True,
            stdout=subprocess.PIPE if self._logs is not None else None,
            stderr=subprocess.PIPE if self._logs is not None else None,
        )
        child = ManagedChild(name, process, process.pid)
        if self._logs is not None:
            assert process.stdout is not None
            assert process.stderr is not None
            try:
                self._captures[process.pid] = self._logs.capture_child(
                    _CHILD_LOG_COMPONENTS[name],
                    stdout_pipe=cast(BinaryIO, process.stdout),
                    stderr_pipe=cast(BinaryIO, process.stderr),
                )
            except BaseException:
                self._abort_unregistered_process(process)
                raise
        return child

    def poll(self, child: ManagedChild) -> int | None:
        return child.process.poll()

    def group_is_alive(self, child: ManagedChild) -> bool:
        # Reap an exited direct wrapper before probing the group so the wrapper's
        # zombie does not make an otherwise settled group appear live.
        child.process.poll()
        try:
            os.killpg(child.process_group_id, 0)
        except ProcessLookupError:
            return False
        return True

    def request_termination(self, child: ManagedChild) -> None:
        try:
            os.killpg(child.process_group_id, signal.SIGTERM)
        except ProcessLookupError:
            pass

    def force_kill(self, child: ManagedChild) -> None:
        try:
            os.killpg(child.process_group_id, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def wait(self, child: ManagedChild, timeout: float) -> None:
        child.process.wait(timeout=timeout)

    def finalize_output(self, child: ManagedChild, timeout: float) -> None:
        capture = self._captures.pop(child.process_group_id, None)
        if capture is not None:
            capture.finalize(timeout)

    @staticmethod
    def _abort_unregistered_process(process: subprocess.Popen[bytes]) -> None:
        """Settle a child whose capture failed before ownership registration."""

        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except Exception:  # noqa: BLE001 - preserve the capture setup failure
            pass
        for pipe in (process.stdout, process.stderr):
            if pipe is None:
                continue
            try:
                pipe.close()
            except Exception:  # noqa: BLE001 - preserve the setup failure
                pass


class UrlLauncherReadinessPort:
    def status(self, url: str, *, timeout: float) -> int:
        with urlopen(url, timeout=timeout) as response:
            return response.status

    def json(self, url: str, *, timeout: float) -> object:
        with urlopen(url, timeout=timeout) as response:
            return json.load(response)


def _require_supported_platform(platform_name: str) -> None:
    if platform_name == "darwin" or platform_name.startswith("linux"):
        return
    if platform_name == "win32" or platform_name.startswith("cygwin"):
        raise LocalDevError(
            "Native Windows and Cygwin are unsupported. Use WSL2 and run "
            "scripts/dev.sh inside WSL."
        )
    raise LocalDevError(
        f"Unsupported local development platform: {platform_name}. "
        "Supported platforms are Linux, macOS, and WSL2."
    )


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


def resolve_launch_environment(
    *,
    root: Path,
    environ: Mapping[str, str],
) -> dict[str, str]:
    """Load one launcher environment with process values taking precedence."""

    dotenv_environment = {
        name: value
        for name, value in dotenv_values(root / ".env", encoding="utf-8").items()
        if value is not None
    }
    return {**dotenv_environment, **environ}


def build_launch_plan(
    preference: OcrPreference,
    *,
    root: Path,
    platform_name: str,
    environ: Mapping[str, str],
    vector_embedding_preference: VectorEmbeddingPreference,
    embedding_device: Literal["cpu", "cuda"],
    reload_enabled: bool = True,
    run_id: str | None = None,
) -> LaunchPlan:
    """Build commands without executing Docker, Celery, or application processes."""

    _require_supported_platform(platform_name)
    environment = dict(environ)
    if run_id is not None and not is_valid_run_id(run_id):
        raise LocalDevError("Local-development run ID is invalid.")
    if preference.provider == "glmocr" and platform_name == "darwin":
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
    serialized_embedding_preference = serialize_vector_embedding_boot_preference(
        vector_embedding_preference
    )
    host_environment = environment.copy()
    host_environment.update(
        {
            OCR_BOOT_PREFERENCE_ENV: serialized_preference,
            VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV: serialized_embedding_preference,
            "EMBEDDING_DEVICE": embedding_device,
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
    for name, value in worker_defaults.items():
        if name not in configured_worker_names:
            worker_environment[name] = value

    backend_port = environment.get("BACKEND_PORT", "8000")
    frontend_port = environment.get("FRONTEND_PORT", "3000")
    host_environment["FRONTEND_PORT"] = frontend_port
    frontend_host = environment.get("FRONTEND_HOST", "127.0.0.1")
    frontend_environment = environment.copy()
    public_api_url = environment.get(
        "NEXT_PUBLIC_API_URL",
        f"http://localhost:{backend_port}",
    )
    frontend_environment["NEXT_PUBLIC_API_URL"] = public_api_url
    frontend_environment["MATH_READER_INTERNAL_API_URL"] = environment.get(
        "MATH_READER_INTERNAL_API_URL",
        public_api_url,
    )
    external_source_corpora_dir = Path(
        environment.get(
            "EXTERNAL_SOURCE_CORPORA_DIR",
            str(root / ".runtime" / "external_sources"),
        )
    ).expanduser()
    host_environment["EXTERNAL_SOURCE_CORPORA_DIR"] = str(external_source_corpora_dir)
    external_source_worker_environment = worker_environment.copy()
    external_source_worker_environment.update(
        {
            "EXTERNAL_SOURCE_CORPORA_DIR": str(external_source_corpora_dir),
        }
    )
    if run_id is not None:
        _add_process_log_context(host_environment, run_id, "backend")
        _add_process_log_context(worker_environment, run_id, "celery-worker")
        _add_process_log_context(
            external_source_worker_environment,
            run_id,
            "external-source-worker",
        )
        _add_process_log_context(frontend_environment, run_id, "frontend")
    keep_compose = environment.get("DEV_KEEP_COMPOSE", "0").strip().lower() in {
        "1",
        "true",
        "yes",
    }

    return LaunchPlan(
        provider=preference.provider,
        keep_compose=keep_compose,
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
        external_source_dispatch=Command(
            (
                "uv",
                "run",
                "celery",
                "-A",
                "app.celery_app",
                "call",
                EXTERNAL_SOURCE_DISPATCH_TASK_NAME,
            ),
            backend_dir,
            external_source_worker_environment,
        ),
        frontend_build=(
            None
            if reload_enabled
            else Command(
                ("pnpm", "build"),
                frontend_dir,
                frontend_environment,
            )
        ),
        worker=Command(
            (
                "uv",
                "run",
                "celery",
                "-A",
                "app.celery_app",
                "worker",
                "--loglevel=info",
                "--queues=math_reader.ocr",
                "--concurrency=1",
            ),
            backend_dir,
            worker_environment,
        ),
        external_source_worker=Command(
            (
                "uv",
                "run",
                "celery",
                "-A",
                "app.celery_app",
                "worker",
                "--beat",
                "--loglevel=info",
                "--queues=math_reader.external_sources",
                "--concurrency=1",
            ),
            backend_dir,
            external_source_worker_environment,
        ),
        backend=Command(
            (
                "uv",
                "run",
                "uvicorn",
                "app.main:app",
                *(("--reload",) if reload_enabled else ()),
                "--no-access-log",
                "--port",
                backend_port,
            ),
            backend_dir,
            host_environment,
        ),
        frontend=Command(
            (
                "pnpm",
                "dev" if reload_enabled else "start",
                "-H",
                frontend_host,
                "-p",
                frontend_port,
            ),
            frontend_dir,
            frontend_environment,
        ),
        cleanup_compose=cleanup_compose,
        glm_health_url="http://127.0.0.1:8080/health",
        glm_models_url="http://127.0.0.1:8080/v1/models",
        backend_ready_url=f"http://127.0.0.1:{backend_port}/health",
        frontend_ready_url=f"http://{frontend_host}:{frontend_port}",
    )


def _add_process_log_context(
    environment: dict[str, str],
    run_id: str,
    component: str,
) -> None:
    environment[DEV_RUN_ID_ENV] = run_id
    environment[DEV_LOG_COMPONENT_ENV] = component


class LocalDevLauncher:
    """Execute one launch plan and retain ownership through complete cleanup."""

    def __init__(
        self,
        plan: LaunchPlan,
        *,
        runtime_ports: LauncherRuntimePorts,
        logs: LocalDevLogRun | None = None,
    ) -> None:
        self.plan = plan
        self.runtime_ports = runtime_ports
        self._executor = runtime_ports.executor
        self._processes = runtime_ports.processes
        self._readiness = runtime_ports.readiness
        self._clock = runtime_ports.clock
        self._interruptions = runtime_ports.interruptions
        self._logs = logs
        self._children: list[ManagedChild] = []
        self._compose_owned = False
        self._cleanup_complete = False
        self._glm_startup_deadline: float | None = None
        self._glm_next_probe_at: float | None = None
        self._glm_timeout_reported = False

    def run(self) -> int:
        returncode = 1
        primary_failure: BaseException | None = None
        try:
            try:
                self.start()
                returncode = self.wait()
            except LauncherInterrupted:
                pass
            except BaseException as exc:
                primary_failure = exc
            self._interruptions.begin_cleanup()
        except LauncherInterrupted:
            pass

        cleanup_failure: CleanupError | None = None
        try:
            self.cleanup()
        except CleanupError as exc:
            cleanup_failure = exc

        if cleanup_failure is not None and (
            self._interruptions.exit_code is not None or primary_failure is not None
        ):
            self._log(str(cleanup_failure), error=True)
        if self._interruptions.exit_code is not None:
            return self._interruptions.exit_code
        if primary_failure is not None:
            raise primary_failure
        if cleanup_failure is not None:
            raise cleanup_failure
        return returncode

    def start(self) -> None:
        self._require_commands()
        if self.plan.stop_stale_glm is not None:
            self._log("Stopping any previously selected GLM-OCR service...")
            self._execute(self.plan.stop_stale_glm)

        self._log("Starting Docker Compose infrastructure...")
        self._compose_owned = True
        self._execute(self.plan.start_infrastructure)
        self._wait_for_infrastructure()

        self._log("Applying fresh backend migrations...")
        self._execute(self.plan.migrate)

        if self.plan.frontend_build is not None:
            self._log("Building the non-reloading frontend...")
            self._execute(self.plan.frontend_build)

        self._start_and_register_child(
            "external-source worker", self.plan.external_source_worker
        )
        self._log("Checking for due external-source synchronization...")
        self._execute(self.plan.external_source_dispatch)

        if self.plan.provider == "mineru":
            self._start_and_register_child("Celery worker", self.plan.worker)
        self._start_and_register_child("backend", self.plan.backend)
        self._start_and_register_child("frontend", self.plan.frontend)
        self._wait_for_http(
            "backend", self.plan.backend_ready_url, self.plan.backend_timeout_seconds
        )
        self._wait_for_http(
            "frontend", self.plan.frontend_ready_url, self.plan.frontend_timeout_seconds
        )
        ready_message = (
            f"Ready: frontend {self.plan.frontend_ready_url}, "
            f"backend {self.plan.backend_ready_url}."
        )
        if self.plan.provider == "glmocr":
            now = self._clock.monotonic()
            self._glm_startup_deadline = now + self.plan.glm_timeout_seconds
            self._glm_next_probe_at = now
            self._log(
                f"{ready_message} GLM-OCR is still starting; OCR jobs will remain "
                "queued until its worker starts."
            )
        else:
            self._log(ready_message)
        self._log("Press Ctrl+C to stop.")

    def wait(self) -> int:
        while True:
            for child in self._children:
                returncode = self._processes.poll(child)
                if returncode is not None:
                    self._log(f"{child.name} exited with status {returncode}.")
                    return returncode if returncode != 0 else 1
            self._advance_glm_startup()
            self._clock.sleep(0.25)

    def cleanup(self) -> None:
        self._interruptions.begin_cleanup()
        if self._cleanup_complete:
            return

        errors: list[Exception] = []
        force_children: list[ManagedChild] = []
        if self._children:
            self._log("Stopping launcher-owned host processes...")
            for child in reversed(self._children):
                try:
                    self._processes.request_termination(child)
                except Exception as exc:
                    errors.append(exc)
                    force_children.append(child)

            pending = [child for child in self._children if child not in force_children]
            graceful_deadline = (
                self._clock.monotonic() + self.plan.shutdown_timeout_seconds
            )
            while pending and self._clock.monotonic() < graceful_deadline:
                still_alive: list[ManagedChild] = []
                for child in pending:
                    try:
                        if self._processes.group_is_alive(child):
                            still_alive.append(child)
                    except Exception as exc:
                        errors.append(exc)
                        force_children.append(child)
                pending = still_alive
                if pending:
                    self._clock.sleep(0.05)
            for child in pending:
                if child not in force_children:
                    force_children.append(child)

            for child in reversed(force_children):
                self._log(f"Force-stopping uncooperative {child.name}...")
                try:
                    self._processes.force_kill(child)
                except Exception as exc:
                    errors.append(exc)

            settlement_deadline = (
                self._clock.monotonic() + self.plan.shutdown_timeout_seconds
            )
            for child in reversed(self._children):
                try:
                    self._processes.wait(
                        child,
                        timeout=max(0.0, settlement_deadline - self._clock.monotonic()),
                    )
                except subprocess.TimeoutExpired:
                    errors.append(
                        LocalDevError(
                            f"Launcher-owned {child.name} process did not stop and "
                            "reap after force-kill escalation."
                        )
                    )
                except Exception as exc:
                    errors.append(exc)

            unsettled_groups = list(self._children)
            while unsettled_groups and self._clock.monotonic() < settlement_deadline:
                still_alive = []
                for child in unsettled_groups:
                    try:
                        if self._processes.group_is_alive(child):
                            still_alive.append(child)
                    except Exception as exc:
                        errors.append(exc)
                unsettled_groups = still_alive
                if unsettled_groups:
                    self._clock.sleep(0.05)

            for child in reversed(self._children):
                try:
                    self._verify_settled(child)
                except Exception as exc:
                    errors.append(exc)
            output_deadline = (
                self._clock.monotonic() + self.plan.shutdown_timeout_seconds
            )
            for child in reversed(self._children):
                try:
                    self._processes.finalize_output(
                        child,
                        timeout=max(0.0, output_deadline - self._clock.monotonic()),
                    )
                except Exception as exc:
                    errors.append(exc)
            self._children.clear()

        if self._compose_owned:
            if self.plan.keep_compose:
                self._log(
                    "Leaving Docker Compose services running (DEV_KEEP_COMPOSE=1)."
                )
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
                                self.plan.cleanup_compose, result.returncode
                            )
                        )
                except Exception as exc:
                    errors.append(exc)
            self._compose_owned = False

        self._cleanup_complete = True
        if errors:
            raise CleanupError(errors)

    def _require_commands(self) -> None:
        self._executor.require_commands(("docker", "pnpm", "uv", "curl"))

    def _wait_for_infrastructure(self) -> None:
        deadline = self._clock.monotonic() + self.plan.infrastructure_timeout_seconds
        while self._clock.monotonic() < deadline:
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
            self._clock.sleep(1.0)
        raise LocalDevError(
            "PostgreSQL and Redis were not ready within "
            f"{self.plan.infrastructure_timeout_seconds:g} seconds."
        )

    def _advance_glm_startup(self) -> None:
        """Probe GLM without withholding the already-ready web application."""

        if self._glm_startup_deadline is None or self._glm_next_probe_at is None:
            return

        now = self._clock.monotonic()
        if now < self._glm_next_probe_at:
            return

        ready, last_error = self._probe_glm_once()
        now = self._clock.monotonic()
        if ready:
            self._log("GLM-OCR is ready.")
            self._start_and_register_child("Celery worker", self.plan.worker)
            self._glm_startup_deadline = None
            self._glm_next_probe_at = None
            self._log("Ready: OCR processing is available.")
            return

        if now >= self._glm_startup_deadline and not self._glm_timeout_reported:
            self._log(
                "GLM-OCR is still unavailable after "
                f"{self.plan.glm_timeout_seconds:g} seconds ({last_error}). "
                "The web application remains available and the launcher will "
                "keep checking."
            )
            self._glm_timeout_reported = True
        self._glm_next_probe_at = now + self.plan.glm_poll_interval_seconds

    def _probe_glm_once(self) -> tuple[bool, str]:
        try:
            health_status = self._readiness.status(
                self.plan.glm_health_url,
                timeout=5,
            )
            if health_status != 200:
                return (
                    False,
                    f"{self.plan.glm_health_url} returned HTTP {health_status}",
                )
            payload = self._readiness.json(self.plan.glm_models_url, timeout=5)
        except (HTTPError, URLError, OSError, ValueError) as exc:
            return False, str(exc)

        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or not any(
            isinstance(item, dict) and item.get("id") for item in data
        ):
            return False, f"{self.plan.glm_models_url} returned no served model"
        return True, "GLM-OCR is ready."

    def _wait_for_http(self, name: str, url: str, timeout_seconds: float) -> None:
        deadline = self._clock.monotonic() + timeout_seconds
        last_error = f"{name} did not respond successfully."
        while self._clock.monotonic() < deadline:
            self._raise_if_child_exited()
            try:
                status = self._readiness.status(url, timeout=2)
                if 200 <= status < 400:
                    return
                last_error = f"{url} returned HTTP {status}"
            except (HTTPError, URLError, OSError) as exc:
                last_error = str(exc)
            self._clock.sleep(1.0)
        raise LocalDevError(
            f"{name.capitalize()} was not ready within {timeout_seconds:g} seconds. "
            f"Last error: {last_error}"
        )

    def _raise_if_child_exited(self) -> None:
        for child in self._children:
            returncode = self._processes.poll(child)
            if returncode is not None:
                raise LaunchCommandError(
                    Command((child.name,), REPOSITORY_ROOT),
                    returncode if returncode != 0 else 1,
                )

    def _start_child(self, name: str, command: Command) -> ManagedChild:
        self._log(f"Starting {name}...")
        return self._processes.start(name, command)

    def _start_and_register_child(self, name: str, command: Command) -> None:
        with self._interruptions.defer_during_spawn_registration():
            child = self._start_child(name, command)
            self._children.append(child)

    def _verify_settled(self, child: ManagedChild) -> None:
        if self._processes.poll(child) is None:
            raise LocalDevError(
                f"Launcher-owned {child.name} root process was not reaped."
            )
        if self._processes.group_is_alive(child):
            raise LocalDevError(
                f"Launcher-owned {child.name} process group "
                f"{child.process_group_id} still has live members."
            )

    def _execute(
        self,
        command: Command,
        *,
        check: bool = True,
        capture_output: bool = False,
        isolate_process_group: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        return self._executor.execute(
            command,
            check=check,
            capture_output=capture_output,
            isolate_process_group=isolate_process_group,
        )

    def _log(self, message: str, *, error: bool = False) -> None:
        if self._logs is not None:
            self._logs.write_launcher(message, error=error)
            return
        print(f"[dev] {message}", file=sys.stderr if error else sys.stdout, flush=True)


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


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start the local Math Reader application stack."
    )
    parser.add_argument(
        "--no-reload",
        action="store_true",
        help=(
            "run Uvicorn without its file watcher and run a production-built "
            "Next.js frontend without hot reload"
        ),
    )
    return parser.parse_args(argv)


def compose_system_local_dev_launcher(
    plan: LaunchPlan,
    *,
    interruptions: LauncherInterruptState,
    logs: LocalDevLogRun | None = None,
) -> LocalDevLauncher:
    """Assemble the system runtime ports owned by the local-dev process."""

    return LocalDevLauncher(
        plan,
        runtime_ports=LauncherRuntimePorts(
            executor=SystemLauncherExecutor(logs),
            processes=SystemLauncherProcessPort(logs),
            readiness=UrlLauncherReadinessPort(),
            clock=SystemLauncherClock(),
            interruptions=interruptions,
        ),
        logs=logs,
    )


def main(argv: Sequence[str] = ()) -> int:
    args = _parse_args(argv)
    interruptions = LauncherInterruptState()
    previous_handlers = _install_signal_handlers(interruptions)
    logs: LocalDevLogRun | None = None
    try:
        logs = LocalDevLogRun.create(REPOSITORY_ROOT)
        logs.write_launcher(f"Logs: {logs.directory}")
        platform_name = sys.platform
        environment = resolve_launch_environment(
            root=REPOSITORY_ROOT,
            environ=os.environ,
        )
        home = Path.home()
        _require_supported_platform(platform_name)
        repository = ApplicationPreferencesRepository(
            Path(
                resolve_application_preferences_path(
                    platform=platform_name,
                    environ=environment,
                    home=home,
                )
            )
        )
        preference = repository.read_ocr()
        vector_embedding_preference = repository.read_vector_embeddings()
        embedding_device = resolve_vector_embedding_device(vector_embedding_preference)
        if vector_embedding_preference.device == "gpu" and embedding_device == "cpu":
            logs.write_launcher(
                "GPU embeddings are configured, but this PyTorch runtime "
                "has no supported GPU; using CPU.",
                error=True,
            )
        plan = build_launch_plan(
            preference,
            root=REPOSITORY_ROOT,
            platform_name=platform_name,
            environ=environment,
            reload_enabled=not args.no_reload,
            vector_embedding_preference=vector_embedding_preference,
            embedding_device=embedding_device,
            run_id=logs.run_id,
        )
        return compose_system_local_dev_launcher(
            plan,
            interruptions=interruptions,
            logs=logs,
        ).run()
    except LauncherInterrupted as exc:
        return exc.exit_code
    except (LocalDevError, LocalDevLogError, ApplicationPreferencesError) as exc:
        if logs is None:
            print(f"[dev] {exc}", file=sys.stderr)
        else:
            logs.write_launcher(str(exc), error=True)
        if isinstance(exc, LaunchCommandError):
            return exc.returncode
        return 1
    finally:
        if logs is not None:
            try:
                logs.close()
            except LocalDevLogError as exc:
                print(f"[dev] {exc}", file=sys.stderr)
        _restore_signal_handlers(previous_handlers)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
