"""Provider-aware, cross-platform local development launcher.

Shell entry points delegate here so OCR selection, Compose scope, startup
ordering, and exact child-process ownership have one implementation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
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


if sys.platform == "win32":
    import _winapi as _winapi_module
else:
    _winapi_module: Any | None = None


_CREATE_SUSPENDED = 0x00000004
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION = 1
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


def _last_windows_error() -> OSError:
    win_error = getattr(ctypes, "WinError", None)
    get_last_error = getattr(ctypes, "get_last_error", lambda: 0)
    if win_error is not None:
        return cast(OSError, win_error(get_last_error()))
    return OSError(get_last_error(), "Windows API call failed.")


class _JobObjectBasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _IoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _JobObjectExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JobObjectBasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _JobObjectBasicAccountingInformation(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_longlong),
        ("TotalKernelTime", ctypes.c_longlong),
        ("ThisPeriodTotalUserTime", ctypes.c_longlong),
        ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
        ("TotalPageFaultCount", wintypes.DWORD),
        ("TotalProcesses", wintypes.DWORD),
        ("ActiveProcesses", wintypes.DWORD),
        ("TotalTerminatedProcesses", wintypes.DWORD),
    ]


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
        """Replay one pending interruption after exact ownership is registered."""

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

    def wait(self, timeout: float | None = None) -> int: ...


class WindowsJob(Protocol):
    def assign(self, process_handle: object) -> None: ...

    def terminate(self) -> None: ...

    def active_process_count(self) -> int: ...

    def close(self) -> None: ...


class WindowsChildProcess(ChildProcess, Protocol):
    process_handle: object

    def resume_primary_thread(self) -> None: ...

    def close_primary_thread(self) -> None: ...

    def close_process_handle(self) -> None: ...


class _WindowsJob:
    """One native-Windows Job handle configured for kill-on-close ownership."""

    def __init__(self, kernel32: Any) -> None:
        self._kernel32 = kernel32
        self._handle: object | None = kernel32.CreateJobObjectW(None, None)
        if not self._handle:
            raise _last_windows_error()

    @property
    def handle(self) -> object:
        if self._handle is None:
            raise LocalDevError("Windows Job handle was already released.")
        return self._handle

    def configure_kill_on_close(self) -> None:
        information = _JobObjectExtendedLimitInformation()
        information.BasicLimitInformation.LimitFlags = (
            _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        if not self._kernel32.SetInformationJobObject(
            self.handle,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(information),
            ctypes.sizeof(information),
        ):
            raise _last_windows_error()

    def assign(self, process_handle: object) -> None:
        if not self._kernel32.AssignProcessToJobObject(self.handle, process_handle):
            raise _last_windows_error()

    def terminate(self) -> None:
        if not self._kernel32.TerminateJobObject(self.handle, 1):
            raise _last_windows_error()

    def active_process_count(self) -> int:
        information = _JobObjectBasicAccountingInformation()
        if not self._kernel32.QueryInformationJobObject(
            self.handle,
            _JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION,
            ctypes.byref(information),
            ctypes.sizeof(information),
            None,
        ):
            raise _last_windows_error()
        return int(information.ActiveProcesses)

    def close(self) -> None:
        if self._handle is None:
            return
        if not self._kernel32.CloseHandle(self._handle):
            raise _last_windows_error()
        self._handle = None


class _WindowsProcess:
    """The process and primary-thread handles returned by CreateProcess."""

    def __init__(
        self,
        winapi: Any,
        process_handle: object,
        thread_handle: object,
        pid: int,
        argv: tuple[str, ...],
    ) -> None:
        self._winapi = winapi
        self.process_handle: object | None = process_handle
        self._thread_handle: object | None = thread_handle
        self.pid = pid
        self.argv = argv
        self.returncode: int | None = None

    @property
    def primary_thread_open(self) -> bool:
        return self._thread_handle is not None

    def _retained_process_handle(self) -> object:
        if self.process_handle is None:
            raise LocalDevError("Windows process handle was already released.")
        return self.process_handle

    def poll(self) -> int | None:
        if self.returncode is None:
            result = self._winapi.WaitForSingleObject(
                self._retained_process_handle(),
                0,
            )
            if result == self._winapi.WAIT_OBJECT_0:
                self.returncode = self._winapi.GetExitCodeProcess(
                    self._retained_process_handle()
                )
        return self.returncode

    def send_signal(self, sig: int) -> None:
        os.kill(self.pid, sig)

    def terminate(self) -> None:
        self._winapi.TerminateProcess(self._retained_process_handle(), 1)

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is not None:
            return self.returncode
        if timeout is None:
            timeout_milliseconds = self._winapi.INFINITE
        elif timeout <= 0:
            timeout_milliseconds = 0
        else:
            timeout_milliseconds = int(timeout * 1000)
        result = self._winapi.WaitForSingleObject(
            self._retained_process_handle(),
            timeout_milliseconds,
        )
        if result == self._winapi.WAIT_TIMEOUT:
            raise subprocess.TimeoutExpired(
                self.argv,
                0.0 if timeout is None else timeout,
            )
        if result != self._winapi.WAIT_OBJECT_0:
            raise LocalDevError(
                f"Unexpected Windows wait result for process {self.pid}: {result}"
            )
        self.returncode = self._winapi.GetExitCodeProcess(
            self._retained_process_handle()
        )
        assert self.returncode is not None
        return self.returncode

    def resume_primary_thread(self) -> None:
        if self._thread_handle is None:
            raise LocalDevError("Windows primary-thread handle was already released.")
        previous_suspend_count = self._winapi.ResumeThread(self._thread_handle)
        if previous_suspend_count == 0xFFFFFFFF:
            raise _last_windows_error()

    def close_primary_thread(self) -> None:
        if self._thread_handle is None:
            return
        self._winapi.CloseHandle(self._thread_handle)
        self._thread_handle = None

    def close_process_handle(self) -> None:
        if self.process_handle is None:
            return
        self._winapi.CloseHandle(self.process_handle)
        self.process_handle = None


@dataclass(slots=True)
class ManagedChild:
    """One direct child and its exact POSIX group or native-Windows Job."""

    name: str
    process: ChildProcess
    native_windows: bool
    process_group_id: int | None = None
    windows_job: WindowsJob | None = None
    windows_job_assigned: bool = True
    termination_requested: bool = False
    force_requested: bool = False
    windows_process_handle_released: bool = False
    windows_job_released: bool = False

    def __post_init__(self) -> None:
        if self.native_windows:
            if self.windows_job is None:
                raise ValueError("Native-Windows children require an owned Job.")
            return
        if self.process_group_id is None:
            self.process_group_id = self.process.pid

    def request_termination(self) -> None:
        if self.termination_requested:
            return
        self.termination_requested = True
        if self.native_windows:
            if not self.windows_job_assigned:
                self.process.terminate()
                return
            ctrl_break = getattr(signal, "CTRL_BREAK_EVENT", 1)
            try:
                self.process.send_signal(ctrl_break)
            except ProcessLookupError:
                return
            except OSError as exc:
                if getattr(exc, "winerror", None) == 87:
                    return
                raise
            return
        assert self.process_group_id is not None
        try:
            os.killpg(self.process_group_id, signal.SIGTERM)
        except ProcessLookupError:
            return

    def force_kill(self) -> None:
        if self.force_requested:
            return
        self.force_requested = True
        if not self.native_windows:
            assert self.process_group_id is not None
            try:
                os.killpg(self.process_group_id, signal.SIGKILL)
            except ProcessLookupError:
                return
            return
        assert self.windows_job is not None
        if self.windows_job_assigned:
            self.windows_job.terminate()
        else:
            self.process.terminate()

    def ownership_is_active(self) -> bool:
        root_is_active = self.process.poll() is None
        if self.native_windows:
            if not root_is_active:
                self.release_reaped_root_process_handle()
            if self.windows_job_released:
                return root_is_active
            assert self.windows_job is not None
            return self.windows_job.active_process_count() != 0 or root_is_active
        assert self.process_group_id is not None
        try:
            os.killpg(self.process_group_id, 0)
        except ProcessLookupError:
            return root_is_active
        return True

    def verify_settled(self) -> None:
        root_is_active = self.process.poll() is None
        if self.native_windows:
            if root_is_active:
                raise LocalDevError(
                    f"Launcher-owned {self.name} root process was not reaped."
                )
            if not self.windows_process_handle_released:
                raise LocalDevError(
                    f"Launcher-owned {self.name} root process handle is still retained."
                )
            if self.windows_job_released:
                return
            assert self.windows_job is not None
            active_count = self.windows_job.active_process_count()
            if active_count != 0:
                raise LocalDevError(
                    f"Launcher-owned {self.name} Job still has "
                    f"{active_count} active process(es)."
                )
            return
        assert self.process_group_id is not None
        try:
            os.killpg(self.process_group_id, 0)
        except ProcessLookupError:
            if root_is_active:
                raise LocalDevError(
                    f"Launcher-owned {self.name} root process was not reaped."
                )
            return
        if root_is_active:
            raise LocalDevError(
                f"Launcher-owned {self.name} root process was not reaped."
            )
        raise LocalDevError(
            f"Launcher-owned {self.name} process group "
            f"{self.process_group_id} still has live members."
        )

    def release_reaped_root_process_handle(self) -> None:
        if not self.native_windows or self.windows_process_handle_released:
            return
        if self.process.returncode is None:
            raise LocalDevError(
                f"Launcher-owned {self.name} root process was not reaped."
            )
        cast(WindowsChildProcess, self.process).close_process_handle()
        self.windows_process_handle_released = True

    def release(self) -> None:
        if not self.native_windows:
            return
        process = cast(WindowsChildProcess, self.process)
        process.close_primary_thread()
        if not self.windows_process_handle_released:
            raise LocalDevError(
                f"Launcher-owned {self.name} root process handle is still retained."
            )
        assert self.windows_job is not None
        if not self.windows_job_released:
            self.windows_job.close()
            self.windows_job_released = True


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


def _windows_kernel32() -> Any:
    if sys.platform != "win32":
        raise LocalDevError("Native-Windows process ownership requires Windows.")
    windows_dll = getattr(ctypes, "WinDLL", None)
    if windows_dll is None:
        raise LocalDevError("ctypes.WinDLL is unavailable on native Windows.")
    kernel32 = windows_dll("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    )
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = (
        wintypes.HANDLE,
        wintypes.HANDLE,
    )
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.QueryInformationJobObject.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
    )
    kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _create_windows_job() -> _WindowsJob:
    job = _WindowsJob(_windows_kernel32())
    try:
        job.configure_kill_on_close()
    except Exception as exc:
        try:
            job.close()
        except Exception as close_error:
            raise CleanupError([exc, close_error]) from exc
        raise
    return job


def _create_suspended_windows_process(command: Command) -> _WindowsProcess:
    if _winapi_module is None:
        raise LocalDevError(
            "Native-Windows child creation requires the CPython _winapi module."
        )
    startup_info_factory = getattr(subprocess, "STARTUPINFO", None)
    if startup_info_factory is None:
        raise LocalDevError(
            "Native-Windows child creation requires subprocess.STARTUPINFO."
        )
    command_line = subprocess.list2cmdline(command.argv)
    cwd = os.fsdecode(command.cwd)
    sys.audit("subprocess.Popen", None, command_line, cwd, command.env)
    process_handle, thread_handle, pid, _thread_id = _winapi_module.CreateProcess(
        None,
        command_line,
        None,
        None,
        False,
        _CREATE_SUSPENDED | _CREATE_NEW_PROCESS_GROUP,
        command.env,
        cwd,
        startup_info_factory(),
    )
    return _WindowsProcess(
        _winapi_module,
        process_handle,
        thread_handle,
        pid,
        command.argv,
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
        self._compose_cleanup_attempted = False
        self._compose_cleanup_error: Exception | None = None
        self._cleanup_complete = False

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
            print(f"[dev] {cleanup_failure}", file=sys.stderr)
        if self._interruptions.exit_code is not None:
            return self._interruptions.exit_code
        if primary_failure is not None:
            raise primary_failure
        if cleanup_failure is not None:
            raise cleanup_failure
        return returncode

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
            poll_query_failures: set[int] = set()
            process_handle_release_failures: set[int] = set()
            while self._monotonic() < deadline:
                active = False
                for child in self._children:
                    if id(child) in poll_query_failures:
                        continue
                    try:
                        active = child.ownership_is_active() or active
                    except Exception as exc:
                        errors.append(exc)
                        poll_query_failures.add(id(child))
                        if (
                            child.native_windows
                            and child.process.returncode is not None
                            and not child.windows_process_handle_released
                        ):
                            process_handle_release_failures.add(id(child))
                if not active:
                    break
                self._sleep(0.05)

            for child in reversed(self._children):
                if id(child) in process_handle_release_failures:
                    continue
                try:
                    needs_force = child.ownership_is_active()
                except Exception as exc:
                    errors.append(exc)
                    process_handle_release_failed = (
                        child.native_windows
                        and child.process.returncode is not None
                        and not child.windows_process_handle_released
                    )
                    if process_handle_release_failed:
                        process_handle_release_failures.add(id(child))
                    needs_force = not process_handle_release_failed
                if needs_force:
                    self._log(f"Force-stopping uncooperative {child.name}...")
                    try:
                        child.force_kill()
                    except Exception as exc:
                        errors.append(exc)

            post_kill_deadline = self._monotonic() + min(
                self.plan.shutdown_timeout_seconds,
                2.0,
            )
            post_force_query_failures: set[int] = set()
            while self._monotonic() < post_kill_deadline:
                active = False
                for child in self._children:
                    child_id = id(child)
                    if (
                        child_id in post_force_query_failures
                        or child_id in process_handle_release_failures
                    ):
                        continue
                    try:
                        active = child.ownership_is_active() or active
                    except Exception as exc:
                        errors.append(exc)
                        post_force_query_failures.add(child_id)
                        if (
                            child.native_windows
                            and child.process.returncode is not None
                            and not child.windows_process_handle_released
                        ):
                            process_handle_release_failures.add(child_id)
                if not active:
                    break
                self._sleep(0.05)

            unsettled: list[ManagedChild] = []
            for child in reversed(self._children):
                if id(child) in process_handle_release_failures:
                    unsettled.append(child)
                    continue
                remaining = max(0.0, post_kill_deadline - self._monotonic())
                root_reaped = False
                try:
                    child.process.wait(timeout=remaining)
                    root_reaped = True
                except subprocess.TimeoutExpired:
                    error = LocalDevError(
                        f"Launcher-owned {child.name} process did not stop and "
                        "reap after force-kill escalation."
                    )
                    errors.append(error)
                except Exception as exc:
                    errors.append(exc)
                root_handle_released = not child.native_windows
                if root_reaped:
                    try:
                        child.release_reaped_root_process_handle()
                        root_handle_released = True
                    except Exception as exc:
                        errors.append(exc)
                verified = False
                if root_handle_released:
                    try:
                        child.verify_settled()
                        verified = True
                    except Exception as exc:
                        errors.append(exc)
                released = False
                if verified:
                    try:
                        child.release()
                        released = True
                    except Exception as exc:
                        errors.append(exc)
                if not (verified and released):
                    unsettled.append(child)
            self._children = list(reversed(unsettled))

        if self._compose_owned:
            if self.plan.keep_compose:
                self._log(
                    "Leaving Docker Compose services running (DEV_KEEP_COMPOSE=1)."
                )
                self._compose_owned = False
            elif not self._compose_cleanup_attempted:
                self._compose_cleanup_attempted = True
                self._log("Stopping launcher-owned Docker Compose services...")
                try:
                    result = self._execute(
                        self.plan.cleanup_compose,
                        check=False,
                        isolate_process_group=True,
                    )
                    if result.returncode != 0:
                        self._compose_cleanup_error = LaunchCommandError(
                            self.plan.cleanup_compose,
                            result.returncode,
                        )
                    else:
                        self._compose_owned = False
                except Exception as exc:
                    self._compose_cleanup_error = exc
            if self._compose_cleanup_error is not None:
                errors.append(self._compose_cleanup_error)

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
            return self._start_suspended_windows_child(name, command)
        process = subprocess.Popen(
            command.argv,
            cwd=command.cwd,
            env=command.env,
            start_new_session=True,
        )
        return ManagedChild(
            name,
            process,
            False,
            process_group_id=process.pid,
        )

    def _start_and_register_child(self, name: str, command: Command) -> None:
        with self._interruptions.defer_during_spawn_registration():
            child = self._start_child(name, command)
            self._children.append(child)
            if not child.native_windows:
                return
            windows_process = cast(WindowsChildProcess, child.process)
            try:
                windows_process.resume_primary_thread()
            except Exception as exc:
                self._settle_failed_registered_windows_spawn(
                    child,
                    exc,
                    close_primary_thread=True,
                )
            try:
                windows_process.close_primary_thread()
            except Exception as exc:
                self._settle_failed_registered_windows_spawn(
                    child,
                    exc,
                    close_primary_thread=False,
                    retain_for_handle_failure=True,
                )

    def _start_suspended_windows_child(
        self,
        name: str,
        command: Command,
    ) -> ManagedChild:
        job = _create_windows_job()
        try:
            process = _create_suspended_windows_process(command)
        except Exception as exc:
            try:
                job.close()
            except Exception as close_error:
                raise CleanupError([exc, close_error]) from exc
            raise

        try:
            job.assign(process.process_handle)
        except Exception as exc:
            child = ManagedChild(
                name,
                process,
                True,
                windows_job=job,
                windows_job_assigned=False,
            )
            settlement_errors = self._settle_unassigned_suspended_windows_root(child)
            if settlement_errors:
                self._children.append(child)
                raise CleanupError([exc, *settlement_errors]) from exc
            raise

        return ManagedChild(name, process, True, windows_job=job)

    def _settle_unassigned_suspended_windows_root(
        self,
        child: ManagedChild,
    ) -> list[Exception]:
        errors: list[Exception] = []
        child.termination_requested = True
        child.force_requested = True
        try:
            child.process.terminate()
        except Exception as exc:
            errors.append(exc)
        try:
            cast(WindowsChildProcess, child.process).close_primary_thread()
        except Exception as exc:
            errors.append(exc)
        try:
            child.process.wait(timeout=self.plan.shutdown_timeout_seconds)
        except Exception as exc:
            errors.append(exc)
        else:
            try:
                child.release_reaped_root_process_handle()
            except Exception as exc:
                errors.append(exc)
            else:
                try:
                    child.verify_settled()
                except Exception as exc:
                    errors.append(exc)
        if not errors:
            try:
                child.release()
            except Exception as exc:
                errors.append(exc)
        return errors

    def _settle_failed_registered_windows_spawn(
        self,
        child: ManagedChild,
        original_failure: Exception,
        *,
        close_primary_thread: bool,
        retain_for_handle_failure: bool = False,
    ) -> None:
        errors: list[Exception] = []
        process = cast(WindowsChildProcess, child.process)
        child.termination_requested = True
        deadline = self._monotonic() + self.plan.shutdown_timeout_seconds
        if close_primary_thread:
            try:
                process.close_primary_thread()
            except Exception as exc:
                errors.append(exc)
        try:
            child.force_kill()
        except Exception as exc:
            errors.append(exc)
        try:
            child.process.wait(timeout=max(0.0, deadline - self._monotonic()))
        except Exception as exc:
            errors.append(exc)
            root_handle_released = False
        else:
            try:
                child.release_reaped_root_process_handle()
                root_handle_released = True
            except Exception as exc:
                errors.append(exc)
                root_handle_released = False
        if root_handle_released:
            while self._monotonic() < deadline:
                try:
                    if not child.ownership_is_active():
                        break
                except Exception as exc:
                    errors.append(exc)
                    break
                self._sleep(0.05)
        if retain_for_handle_failure:
            errors.insert(0, original_failure)
        if root_handle_released:
            try:
                child.verify_settled()
            except Exception as exc:
                errors.append(exc)
        if not errors:
            try:
                child.release()
            except Exception as exc:
                errors.append(exc)
        if errors:
            reported_errors = errors
            if original_failure not in errors:
                reported_errors = [original_failure, *errors]
            raise CleanupError(reported_errors) from original_failure
        self._children.remove(child)
        raise original_failure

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
