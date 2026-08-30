"""Bounded subprocess execution, cancellation, and scrubbed environments."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import selectors
import signal
import stat
import subprocess
import threading
import time
from collections.abc import Callable
from typing import Literal


MINERU_TERMINATION_GRACE_SECONDS = 30.0
MINERU_KILL_GRACE_SECONDS = 5.0
TEX_TERMINATION_GRACE_SECONDS = 1.0
TEX_KILL_GRACE_SECONDS = 5.0
_SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"


class ProcessReapError(RuntimeError):
    """An owned subprocess group did not settle inside its hard cleanup bound."""


@dataclass(frozen=True, slots=True)
class ProcessOutcome:
    returncode: int | None
    timed_out: bool = False
    cancelled: bool = False
    output_limited: bool = False
    output: bytes = b""


class ActiveJob:
    """Own one subprocess group and coordinate unary execution with cancel."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.cancel_requested = threading.Event()
        self.done = threading.Event()
        self._process: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._termination_lock = threading.Lock()
        self._terminal_lock = threading.Lock()
        self._terminal_status: str | None = None
        self.reap_failed = threading.Event()
        self._termination_grace_seconds = TEX_TERMINATION_GRACE_SECONDS
        self._kill_grace_seconds = TEX_KILL_GRACE_SECONDS

    def attach(
        self,
        process: subprocess.Popen[bytes],
        *,
        termination_grace_seconds: float,
        kill_grace_seconds: float,
    ) -> None:
        with self._lock:
            self._process = process
            self._termination_grace_seconds = termination_grace_seconds
            self._kill_grace_seconds = kill_grace_seconds
        if self.cancel_requested.is_set():
            self.terminate()

    def detach(self, process: subprocess.Popen[bytes]) -> None:
        with self._lock:
            if self._process is process:
                self._process = None

    def request_cancel(self) -> bool:
        with self._terminal_lock:
            if self._terminal_status is not None:
                return False
            self.cancel_requested.set()
        self.terminate()
        return True

    def publish_result(self, publisher: object) -> bool:
        """Linearize complete result publication against explicit cancel."""

        if not callable(publisher):
            raise TypeError("host-tool result publisher must be callable")
        with self._terminal_lock:
            if self.cancel_requested.is_set():
                return False
            publisher()
            self._terminal_status = "succeeded"
            return True

    def complete(self, status: str) -> str:
        with self._terminal_lock:
            if self._terminal_status is not None:
                return self._terminal_status
            if self.cancel_requested.is_set():
                self._terminal_status = "cancelled"
            else:
                self._terminal_status = status
            return self._terminal_status

    def terminate(self) -> None:
        with self._termination_lock:
            with self._lock:
                process = self._process
                termination_grace_seconds = self._termination_grace_seconds
                kill_grace_seconds = self._kill_grace_seconds
            if process is not None:
                try:
                    _terminate_and_reap(
                        process,
                        termination_grace_seconds=termination_grace_seconds,
                        kill_grace_seconds=kill_grace_seconds,
                    )
                except ProcessReapError:
                    self.reap_failed.set()
                    with self._terminal_lock:
                        self._terminal_status = "failed"
                    raise


@dataclass(frozen=True, slots=True)
class JobAdmission:
    """One atomic decision about whether a published job may start."""

    status: Literal["admitted", "duplicate", "pre_cancelled"]
    job: ActiveJob | None = None


class JobRegistry:
    """Bounded in-memory cancellation/replay state; never a durable job system."""

    def __init__(
        self,
        *,
        completed_limit: int = 4096,
        pre_cancel_limit: int = 4096,
        pre_cancel_ttl_seconds: float = 60.0,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if completed_limit < 1 or pre_cancel_limit < 1:
            raise ValueError("host-tool registry limits must be positive")
        if pre_cancel_ttl_seconds <= 0:
            raise ValueError("host-tool pre-cancel TTL must be positive")
        if not callable(monotonic):
            raise TypeError("host-tool registry clock must be callable")
        self._active: dict[str, ActiveJob] = {}
        self._completed_order: deque[str] = deque()
        self._completed: set[str] = set()
        self._completed_limit = completed_limit
        self._pre_cancelled: dict[str, float] = {}
        self._pre_cancel_limit = pre_cancel_limit
        self._pre_cancel_ttl_seconds = pre_cancel_ttl_seconds
        self._monotonic = monotonic
        self._lock = threading.Lock()

    def _prune_pre_cancelled(self, now: float) -> None:
        expired = [
            job_id
            for job_id, expires_at in self._pre_cancelled.items()
            if expires_at <= now
        ]
        for job_id in expired:
            del self._pre_cancelled[job_id]

    def begin(self, job_id: str) -> JobAdmission:
        with self._lock:
            now = self._monotonic()
            self._prune_pre_cancelled(now)
            if job_id in self._pre_cancelled:
                del self._pre_cancelled[job_id]
                self._remember_completed(job_id)
                return JobAdmission("pre_cancelled")
            if self._active or job_id in self._completed:
                return JobAdmission("duplicate")
            job = ActiveJob(job_id)
            self._active[job_id] = job
            return JobAdmission("admitted", job)

    def _remember_completed(self, job_id: str) -> None:
        self._completed.add(job_id)
        self._completed_order.append(job_id)
        while len(self._completed_order) > self._completed_limit:
            self._completed.discard(self._completed_order.popleft())

    def finish(self, job: ActiveJob) -> None:
        with self._lock:
            if self._active.get(job.job_id) is job:
                del self._active[job.job_id]
                self._remember_completed(job.job_id)
        job.done.set()

    def cancel(self, job_id: str) -> Literal["cancelled", "not_active", "unknown"]:
        with self._lock:
            job = self._active.get(job_id)
            completed = job_id in self._completed
            if job is None and not completed:
                now = self._monotonic()
                self._prune_pre_cancelled(now)
                if job_id not in self._pre_cancelled:
                    while len(self._pre_cancelled) >= self._pre_cancel_limit:
                        del self._pre_cancelled[next(iter(self._pre_cancelled))]
                    self._pre_cancelled[job_id] = now + self._pre_cancel_ttl_seconds
                return "cancelled"
        if job is None:
            return "not_active"
        if not job.request_cancel():
            return "not_active"
        maximum_cleanup = (
            MINERU_TERMINATION_GRACE_SECONDS + MINERU_KILL_GRACE_SECONDS + 1.0
        )
        if not job.done.wait(maximum_cleanup):
            raise ProcessReapError("cancelled job did not reach a terminal state")
        return "cancelled" if job._terminal_status == "cancelled" else "not_active"

    def cancel_all(self) -> None:
        with self._lock:
            jobs = tuple(self._active.values())
        for job in jobs:
            job.request_cancel()
        for job in jobs:
            if not job.done.wait(
                MINERU_TERMINATION_GRACE_SECONDS + MINERU_KILL_GRACE_SECONDS + 1.0
            ):
                raise ProcessReapError("active host-tool job did not settle")


def _scrubbed_tex_environment(workspace: Path) -> dict[str, str]:
    return {
        "PATH": _SAFE_PATH,
        "HOME": str(workspace),
        "TMPDIR": str(workspace),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
        "SOURCE_DATE_EPOCH": "0",
        "openin_any": "p",
        "openout_any": "p",
    }


def _mineru_environment(workspace: Path) -> dict[str, str]:
    environment = {
        "PATH": os.environ.get("PATH", _SAFE_PATH),
        "HOME": os.environ.get("HOME", str(workspace)),
        "TMPDIR": str(workspace),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
    }
    for name in (
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "XDG_CACHE_HOME",
        "HF_HOME",
        "MINERU_MODEL_SOURCE",
    ):
        value = os.environ.get(name)
        if value:
            environment[name] = value
    return environment


def _signal_process_group(
    process: subprocess.Popen[bytes], selected_signal: int
) -> None:
    try:
        if os.name == "posix":
            os.killpg(process.pid, selected_signal)
        elif process.poll() is None:
            process.send_signal(selected_signal)
    except ProcessLookupError:
        pass


def _process_group_exists(process_group_id: int) -> bool:
    if os.name != "posix":
        return False
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_process(process: subprocess.Popen[bytes], timeout: float) -> bool:
    try:
        process.wait(timeout=max(timeout, 0.0))
    except subprocess.TimeoutExpired:
        return False
    return True


def _terminate_and_reap(
    process: subprocess.Popen[bytes],
    *,
    termination_grace_seconds: float,
    kill_grace_seconds: float,
    deadline: float | None = None,
) -> None:
    process_group_id = process.pid
    if process.poll() is None or _process_group_exists(process_group_id):
        _signal_process_group(process, signal.SIGTERM)
    graceful_deadline = time.monotonic() + termination_grace_seconds
    if deadline is not None:
        graceful_deadline = min(graceful_deadline, deadline)
    while time.monotonic() < graceful_deadline:
        process.poll()
        if process.poll() is not None and not _process_group_exists(process_group_id):
            process.wait()
            return
        time.sleep(0.01)
    kill_signal = getattr(signal, "SIGKILL", signal.SIGTERM)
    if process.poll() is None or _process_group_exists(process_group_id):
        _signal_process_group(process, kill_signal)
    kill_deadline = time.monotonic() + kill_grace_seconds
    if deadline is not None:
        kill_deadline = min(kill_deadline, deadline)
    if not _wait_process(process, kill_deadline - time.monotonic()):
        raise ProcessReapError("host-tool subprocess could not be reaped after KILL")
    while _process_group_exists(process_group_id) and time.monotonic() < kill_deadline:
        time.sleep(0.01)
    if _process_group_exists(process_group_id):
        raise ProcessReapError("host-tool subprocess group survived KILL")


def _run_process(
    argv: tuple[str, ...],
    *,
    cwd: Path,
    environment: dict[str, str],
    deadline: float,
    cleanup_deadline: float | None = None,
    job: ActiveJob | None = None,
    capture_limit: int | None = None,
    workspace_limit_root: Path | None = None,
    max_workspace_bytes: int | None = None,
    max_workspace_files: int | None = None,
    termination_grace_seconds: float = TEX_TERMINATION_GRACE_SECONDS,
    kill_grace_seconds: float = TEX_KILL_GRACE_SECONDS,
) -> ProcessOutcome:
    if job is not None and job.cancel_requested.is_set():
        return ProcessOutcome(None, cancelled=True)
    if time.monotonic() >= deadline:
        return ProcessOutcome(None, timed_out=True)
    stdout: int | None = subprocess.DEVNULL
    if capture_limit is not None:
        stdout = subprocess.PIPE
    process: subprocess.Popen[bytes] | None = None
    output = bytearray()
    selector: selectors.BaseSelector | None = None
    output_fd: int | None = None
    attached = False
    settlement_attempted = False

    def settle_process() -> None:
        nonlocal settlement_attempted
        if settlement_attempted:
            return
        settlement_attempted = True
        assert process is not None
        if job is not None:
            job.terminate()
        else:
            _terminate_and_reap(
                process,
                termination_grace_seconds=termination_grace_seconds,
                kill_grace_seconds=kill_grace_seconds,
                deadline=cleanup_deadline,
            )

    try:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        if job is not None:
            job.attach(
                process,
                termination_grace_seconds=termination_grace_seconds,
                kill_grace_seconds=kill_grace_seconds,
            )
            attached = True
        if capture_limit is not None:
            assert process.stdout is not None
            output_fd = process.stdout.fileno()
            os.set_blocking(output_fd, False)
            selector = selectors.DefaultSelector()
            selector.register(output_fd, selectors.EVENT_READ)
        next_workspace_check = time.monotonic()
        while True:
            if job is not None and job.cancel_requested.is_set():
                settle_process()
                return ProcessOutcome(
                    process.returncode, cancelled=True, output=bytes(output)
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                settle_process()
                return ProcessOutcome(
                    process.returncode, timed_out=True, output=bytes(output)
                )
            if (
                workspace_limit_root is not None
                and max_workspace_bytes is not None
                and max_workspace_files is not None
                and time.monotonic() >= next_workspace_check
            ):
                try:
                    file_count, total_bytes = _workspace_usage(workspace_limit_root)
                except OSError:
                    settle_process()
                    return ProcessOutcome(
                        process.returncode,
                        output_limited=True,
                        output=bytes(output),
                    )
                if (
                    file_count > max_workspace_files
                    or total_bytes > max_workspace_bytes
                ):
                    settle_process()
                    return ProcessOutcome(
                        process.returncode,
                        output_limited=True,
                        output=bytes(output),
                    )
                next_workspace_check = time.monotonic() + 0.1
            if selector is not None and output_fd is not None:
                for _key, _mask in selector.select(min(0.05, remaining)):
                    try:
                        chunk = os.read(output_fd, 64 * 1024)
                    except BlockingIOError:
                        chunk = b""
                    if chunk:
                        assert capture_limit is not None
                        capacity = capture_limit - len(output)
                        output.extend(chunk[: max(capacity, 0)])
                        if len(chunk) > capacity:
                            settle_process()
                            return ProcessOutcome(
                                process.returncode,
                                output_limited=True,
                                output=bytes(output),
                            )
                returncode = process.poll()
                if returncode is not None:
                    while True:
                        try:
                            tail = os.read(output_fd, 64 * 1024)
                        except BlockingIOError:
                            break
                        if not tail:
                            break
                        assert capture_limit is not None
                        capacity = capture_limit - len(output)
                        output.extend(tail[: max(capacity, 0)])
                        if len(tail) > capacity:
                            return ProcessOutcome(
                                returncode,
                                output_limited=True,
                                output=bytes(output),
                            )
                    process.wait()
                    if _process_group_exists(process.pid):
                        settle_process()
                    if (
                        workspace_limit_root is not None
                        and max_workspace_bytes is not None
                        and max_workspace_files is not None
                    ):
                        try:
                            file_count, total_bytes = _workspace_usage(
                                workspace_limit_root
                            )
                        except OSError:
                            return ProcessOutcome(
                                returncode,
                                output_limited=True,
                                output=bytes(output),
                            )
                        if (
                            file_count > max_workspace_files
                            or total_bytes > max_workspace_bytes
                        ):
                            return ProcessOutcome(
                                returncode,
                                output_limited=True,
                                output=bytes(output),
                            )
                    return ProcessOutcome(returncode, output=bytes(output))
            else:
                try:
                    returncode = process.wait(timeout=min(0.05, remaining))
                except subprocess.TimeoutExpired:
                    continue
                if job is not None and job.cancel_requested.is_set():
                    return ProcessOutcome(returncode, cancelled=True)
                if _process_group_exists(process.pid):
                    settle_process()
                if (
                    workspace_limit_root is not None
                    and max_workspace_bytes is not None
                    and max_workspace_files is not None
                ):
                    try:
                        file_count, total_bytes = _workspace_usage(workspace_limit_root)
                    except OSError:
                        return ProcessOutcome(returncode, output_limited=True)
                    if (
                        file_count > max_workspace_files
                        or total_bytes > max_workspace_bytes
                    ):
                        return ProcessOutcome(returncode, output_limited=True)
                return ProcessOutcome(returncode)
    except OSError:
        if process is None:
            return ProcessOutcome(None)
        if attached or job is None:
            settle_process()
        else:
            _terminate_and_reap(
                process,
                termination_grace_seconds=termination_grace_seconds,
                kill_grace_seconds=kill_grace_seconds,
                deadline=cleanup_deadline,
            )
        raise
    except BaseException:
        if process is not None:
            if attached or job is None:
                settle_process()
            else:
                settlement_attempted = True
                _terminate_and_reap(
                    process,
                    termination_grace_seconds=termination_grace_seconds,
                    kill_grace_seconds=kill_grace_seconds,
                    deadline=cleanup_deadline,
                )
        raise
    finally:
        if selector is not None:
            selector.close()
        if process is not None and process.stdout is not None:
            process.stdout.close()
        if job is not None and process is not None:
            job.detach(process)


def _workspace_usage(root: Path) -> tuple[int, int]:
    file_count = 0
    total_bytes = 0
    for raw_directory, directory_names, file_names in os.walk(
        root, topdown=True, followlinks=False
    ):
        directory = Path(raw_directory)
        for name in directory_names:
            info = (directory / name).lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                raise OSError("unsafe generated workspace member")
        for name in file_names:
            info = (directory / name).lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
                raise OSError("unsafe generated workspace member")
            file_count += 1
            total_bytes += info.st_size
    return file_count, total_bytes
