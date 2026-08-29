#!/usr/bin/env python3
"""Small, dependency-free execution bridge for optional host document tools.

The agent is intentionally not a general command server.  Every executable,
argument, environment variable, working directory, spool member, and resource
limit is selected here.  HTTP carries control metadata only; artifacts are
exchanged through one private spool root.
"""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import selectors
import secrets
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
from typing import Literal


PROTOCOL_VERSION = 1
DEFAULT_BIND = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_REQUEST_BYTES = 64 * 1024
MAX_MINERU_PDF_BYTES = 50 * 1024 * 1024
MAX_TEX_MEMBER_BYTES = 25 * 1024 * 1024
MAX_TEX_TOTAL_BYTES = 100 * 1024 * 1024
MAX_TEX_MEMBERS = 4096
MAX_MINERU_MARKDOWN_BYTES = 32 * 1024 * 1024
MAX_MINERU_CONTENT_LIST_BYTES = 64 * 1024 * 1024
MAX_TEX_RESULT_BYTES = 128 * 1024 * 1024
MAX_TEX_RESULT_MEMBERS = 4096
MAX_SYNCTEX_QUERY_OUTPUT_BYTES = 16 * 1024
MAX_VERSION_OUTPUT_BYTES = 4096
MINERU_TERMINATION_GRACE_SECONDS = 30.0
MINERU_KILL_GRACE_SECONDS = 5.0
TEX_TERMINATION_GRACE_SECONDS = 1.0
TEX_KILL_GRACE_SECONDS = 5.0
STALE_JOB_SECONDS = 24 * 60 * 60

_JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_OBJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_VERSION_RE = re.compile(
    r"(?<![A-Za-z0-9])v?(\d+\.\d+(?:\.\d+)?(?:[-+._]?[A-Za-z0-9]+)*)",
    re.IGNORECASE,
)
_CANCEL_PATH_RE = re.compile(r"^/v1/jobs/([0-9a-f]{32})/cancel$")
_SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"
_STAGING_JOB_RE = re.compile(r"^\.(?:incoming|result|work)-([0-9a-f]{32})(?:-|$)")


class ConfigurationError(RuntimeError):
    """The host agent's process-boot configuration is invalid."""


class RequestRejected(ValueError):
    """A request or its spool job violates the admitted contract."""


class ProcessReapError(RuntimeError):
    """An owned subprocess group did not settle inside its hard cleanup bound."""


@dataclass(frozen=True, slots=True)
class ToolCapability:
    executable: str | None
    version: str | None

    def response(self) -> dict[str, object]:
        return {"available": self.executable is not None, "version": self.version}


@dataclass(frozen=True, slots=True)
class Configuration:
    bind: str
    port: int
    token: str
    spool_root: Path
    mineru: ToolCapability
    pdflatex: ToolCapability
    lualatex: ToolCapability
    synctex: ToolCapability


@dataclass(slots=True)
class AdmittedJobDirectory:
    """Stable directory handles for one admitted spool job."""

    job_id: str
    root_fd: int
    job_fd: int

    def verify_binding(self) -> None:
        expected = os.fstat(self.job_fd)
        current = os.stat(self.job_id, dir_fd=self.root_fd, follow_symlinks=False)
        if not stat.S_ISDIR(current.st_mode) or (current.st_dev, current.st_ino) != (
            expected.st_dev,
            expected.st_ino,
        ):
            raise RequestRejected("job_binding_changed")

    def close(self) -> None:
        os.close(self.job_fd)
        os.close(self.root_fd)

    def __enter__(self) -> AdmittedJobDirectory:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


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
        monotonic: object = time.monotonic,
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


def _is_regular_file(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    return (
        stat.S_ISREG(info.st_mode)
        and not stat.S_ISLNK(info.st_mode)
        and info.st_nlink == 1
    )


def _read_regular_bounded(path: Path, *, max_bytes: int) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size > max_bytes
        ):
            raise RequestRejected("unsafe_spool_member")
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        payload = b"".join(chunks)
        if len(payload) > max_bytes or os.read(descriptor, 1):
            raise RequestRejected("result_too_large")
        return payload
    finally:
        os.close(descriptor)


def _directory_flags() -> int:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    return flags


def _open_directory(name: str | Path, *, dir_fd: int | None = None) -> int:
    descriptor = os.open(name, _directory_flags(), dir_fd=dir_fd)
    if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise RequestRejected("unsafe_spool_member")
    return descriptor


def _read_regular_at(directory_fd: int, name: str, *, max_bytes: int) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(name, flags, dir_fd=directory_fd)
    try:
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size > max_bytes
        ):
            raise RequestRejected("unsafe_spool_member")
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        payload = b"".join(chunks)
        if len(payload) > max_bytes or os.read(descriptor, 1):
            raise RequestRejected("input_too_large")
        return payload
    finally:
        os.close(descriptor)


def _read_member_at(directory_fd: int, member: str, *, max_bytes: int) -> bytes:
    parts = PurePosixPath(_validate_member(member)).parts
    current_fd = os.dup(directory_fd)
    try:
        for part in parts[:-1]:
            next_fd = _open_directory(part, dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd
        return _read_regular_at(current_fd, parts[-1], max_bytes=max_bytes)
    finally:
        os.close(current_fd)


def _open_admitted_job(
    configuration: Configuration,
    job_id: str,
    operation: Literal["mineru", "tex"],
    *,
    allow_result: bool = False,
) -> tuple[Path, list[int], int]:
    descriptors: list[int] = []
    try:
        root_fd = _open_directory(configuration.spool_root)
        descriptors.append(root_fd)
        job_fd = _open_directory(job_id, dir_fd=root_fd)
        descriptors.append(job_fd)
        expected = {"operation.json", "input"}
        if allow_result:
            expected.add("result")
        if set(os.listdir(job_fd)) != expected:
            raise RequestRejected("unexpected_spool_member")
        operation_value = _loads_strict(
            _read_regular_at(job_fd, "operation.json", max_bytes=128)
        )
        if operation_value != {"operation": operation}:
            raise RequestRejected("invalid_operation")
        input_fd = _open_directory("input", dir_fd=job_fd)
        descriptors.append(input_fd)
        return configuration.spool_root / job_id, descriptors, input_fd
    except BaseException:
        for descriptor in reversed(descriptors):
            os.close(descriptor)
        raise


def _write_private_file(path: Path, payload: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            stream.write(payload)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _copy_tex_tree_from_fd(
    source_fd: int,
    destination: Path,
    *,
    prefix: PurePosixPath = PurePosixPath(),
    counters: list[int],
) -> None:
    for name in sorted(os.listdir(source_fd)):
        relative = prefix / name
        member = _validate_member(relative.as_posix())
        info = os.stat(name, dir_fd=source_fd, follow_symlinks=False)
        target = destination.joinpath(*PurePosixPath(member).parts)
        if stat.S_ISDIR(info.st_mode):
            counters[0] += 1
            if counters[0] > MAX_TEX_MEMBERS:
                raise RequestRejected("source_tree_too_large")
            child_fd = _open_directory(name, dir_fd=source_fd)
            try:
                target.mkdir(mode=0o700)
                _copy_tex_tree_from_fd(
                    child_fd,
                    destination,
                    prefix=relative,
                    counters=counters,
                )
            finally:
                os.close(child_fd)
            continue
        payload = _read_regular_at(
            source_fd,
            name,
            max_bytes=MAX_TEX_MEMBER_BYTES,
        )
        counters[0] += 1
        counters[1] += len(payload)
        if counters[0] > MAX_TEX_MEMBERS or counters[1] > MAX_TEX_TOTAL_BYTES:
            raise RequestRejected("source_tree_too_large")
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _write_private_file(target, payload)


def _validate_member(value: object, *, tex_only: bool = False) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise RequestRejected("invalid_member")
    if len(value.encode("utf-8")) > 512:
        raise RequestRejected("invalid_member")
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value:
        raise RequestRejected("invalid_member")
    if any(part in {"", ".", ".."} for part in path.parts):
        raise RequestRejected("invalid_member")
    if tex_only and not value.lower().endswith(".tex"):
        raise RequestRejected("invalid_tex_target")
    return value


def _require_exact_object(
    value: object,
    *,
    required: set[str],
    optional: set[str] = frozenset(),
) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) - required - optional:
        raise RequestRejected("invalid_request")
    if not required.issubset(value):
        raise RequestRejected("invalid_request")
    return value


def _require_protocol(value: object) -> None:
    if type(value) is not int or value != PROTOCOL_VERSION:
        raise RequestRejected("incompatible_protocol")


def _require_job_id(value: object) -> str:
    if not isinstance(value, str) or _JOB_ID_RE.fullmatch(value) is None:
        raise RequestRejected("invalid_job_id")
    return value


def _require_timeout(value: object, *, maximum: float) -> float:
    if type(value) not in {int, float}:
        raise RequestRejected("invalid_timeout")
    selected = float(value)
    if not math.isfinite(selected) or selected <= 0 or selected > maximum:
        raise RequestRejected("invalid_timeout")
    return selected


def _parse_mineru_request(value: object) -> dict[str, object]:
    request = _require_exact_object(
        value,
        required={
            "protocol_version",
            "job_id",
            "method",
            "backend",
            "effort",
            "timeout_seconds",
        },
    )
    _require_protocol(request["protocol_version"])
    request["job_id"] = _require_job_id(request["job_id"])
    if request["method"] != "auto":
        raise RequestRejected("invalid_method")
    if request["backend"] != "hybrid-engine":
        raise RequestRejected("invalid_backend")
    if request["effort"] != "medium":
        raise RequestRejected("invalid_effort")
    request["timeout_seconds"] = _require_timeout(
        request["timeout_seconds"], maximum=21_600.0
    )
    return request


def _parse_tex_request(value: object) -> dict[str, object]:
    request = _require_exact_object(
        value,
        required={
            "protocol_version",
            "job_id",
            "phase",
            "engine",
            "target_member",
            "timeout_seconds",
            "queries",
            "artifact_job_id",
            "artifact_id",
        },
    )
    _require_protocol(request["protocol_version"])
    request["job_id"] = _require_job_id(request["job_id"])
    if request["phase"] not in {"aux", "synctex_compile", "synctex_query"}:
        raise RequestRejected("invalid_phase")
    if request["engine"] not in {"pdflatex", "lualatex"}:
        raise RequestRejected("invalid_engine")
    request["target_member"] = _validate_member(request["target_member"], tex_only=True)
    request["timeout_seconds"] = _require_timeout(
        request["timeout_seconds"], maximum=300.0
    )
    queries = request["queries"]
    if not isinstance(queries, list) or len(queries) > 512:
        raise RequestRejected("invalid_queries")
    admitted_queries: list[dict[str, object]] = []
    for raw_query in queries:
        query = _require_exact_object(
            raw_query,
            required={"object_id", "source_member", "recorder_spelling", "line"},
        )
        object_id = query["object_id"]
        if not isinstance(object_id, str) or _OBJECT_ID_RE.fullmatch(object_id) is None:
            raise RequestRejected("invalid_query")
        source_member = _validate_member(query["source_member"])
        recorder_spelling = query["recorder_spelling"]
        if (
            not isinstance(recorder_spelling, str)
            or not recorder_spelling
            or "\x00" in recorder_spelling
            or "\\" in recorder_spelling
            or ":" in recorder_spelling
            or len(recorder_spelling.encode("utf-8")) > 1024
            or any(ord(character) < 32 for character in recorder_spelling)
        ):
            raise RequestRejected("invalid_query")
        line = query["line"]
        if type(line) is not int or not 1 <= line <= 10_000_000:
            raise RequestRejected("invalid_query")
        admitted_queries.append(
            {
                "object_id": object_id,
                "source_member": source_member,
                "recorder_spelling": recorder_spelling,
                "line": line,
            }
        )
    artifact_job_id = request["artifact_job_id"]
    artifact_id = request["artifact_id"]
    if request["phase"] == "synctex_query":
        request["artifact_job_id"] = _require_job_id(artifact_job_id)
        request["artifact_id"] = _require_job_id(artifact_id)
        if not admitted_queries:
            raise RequestRejected("invalid_queries")
    elif admitted_queries or artifact_job_id is not None or artifact_id is not None:
        raise RequestRejected("invalid_queries")
    request["queries"] = admitted_queries
    return request


def _parse_cancel_request(value: object) -> None:
    request = _require_exact_object(value, required={"protocol_version"})
    _require_protocol(request["protocol_version"])


def _materialize_mineru_input(
    configuration: Configuration,
    job_id: str,
    destination: Path,
) -> AdmittedJobDirectory:
    _job_root, descriptors, input_fd = _open_admitted_job(
        configuration,
        job_id,
        "mineru",
    )
    try:
        if set(os.listdir(input_fd)) != {"source.pdf"}:
            raise RequestRejected("unexpected_spool_member")
        payload = _read_regular_at(
            input_fd,
            "source.pdf",
            max_bytes=MAX_MINERU_PDF_BYTES,
        )
        if not payload:
            raise RequestRejected("input_too_large")
        _write_private_file(destination, payload)
        root_fd = os.dup(descriptors[0])
        try:
            job_fd = os.dup(descriptors[1])
        except BaseException:
            os.close(root_fd)
            raise
        return AdmittedJobDirectory(job_id, root_fd, job_fd)
    except OSError as exc:
        raise RequestRejected("unsafe_spool_member") from exc
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def _materialize_tex_input(
    configuration: Configuration,
    job_id: str,
    destination: Path,
    *,
    target_member: str,
    allow_result: bool = False,
) -> AdmittedJobDirectory:
    _job_root, descriptors, input_fd = _open_admitted_job(
        configuration,
        job_id,
        "tex",
        allow_result=allow_result,
    )
    try:
        if set(os.listdir(input_fd)) != {"source"}:
            raise RequestRejected("unexpected_spool_member")
        source_fd = _open_directory("source", dir_fd=input_fd)
        descriptors.append(source_fd)
        counters = [0, 0]
        _copy_tex_tree_from_fd(source_fd, destination, counters=counters)
        if counters[0] == 0:
            raise RequestRejected("source_tree_too_large")
        target = destination.joinpath(*PurePosixPath(target_member).parts)
        if not _is_regular_file(target):
            raise RequestRejected("target_not_found")
        root_fd = os.dup(descriptors[0])
        try:
            job_fd = os.dup(descriptors[1])
        except BaseException:
            os.close(root_fd)
            raise
        return AdmittedJobDirectory(job_id, root_fd, job_fd)
    except OSError as exc:
        raise RequestRejected("unsafe_spool_member") from exc
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def _admit_query_job(configuration: Configuration, job_id: str) -> AdmittedJobDirectory:
    descriptors: list[int] = []
    try:
        root_fd = _open_directory(configuration.spool_root)
        descriptors.append(root_fd)
        job_fd = _open_directory(job_id, dir_fd=root_fd)
        descriptors.append(job_fd)
        if set(os.listdir(job_fd)) != {"operation.json"}:
            raise RequestRejected("unexpected_spool_member")
        operation = _loads_strict(
            _read_regular_at(job_fd, "operation.json", max_bytes=128)
        )
        if operation != {"operation": "tex_query"}:
            raise RequestRejected("invalid_operation")
        return AdmittedJobDirectory(job_id, os.dup(root_fd), os.dup(job_fd))
    except OSError as exc:
        raise RequestRejected("unsafe_spool_member") from exc
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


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
) -> None:
    process_group_id = process.pid
    if process.poll() is None or _process_group_exists(process_group_id):
        _signal_process_group(process, signal.SIGTERM)
    graceful_deadline = time.monotonic() + termination_grace_seconds
    while time.monotonic() < graceful_deadline:
        process.poll()
        if process.poll() is not None and not _process_group_exists(process_group_id):
            process.wait()
            return
        time.sleep(0.01)
    kill_signal = getattr(signal, "SIGKILL", signal.SIGTERM)
    if process.poll() is None or _process_group_exists(process_group_id):
        _signal_process_group(process, kill_signal)
    if not _wait_process(process, kill_grace_seconds):
        raise ProcessReapError("host-tool subprocess could not be reaped after KILL")
    kill_deadline = time.monotonic() + kill_grace_seconds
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
    stdout: int | None = subprocess.DEVNULL
    if capture_limit is not None:
        stdout = subprocess.PIPE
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
    except OSError:
        return ProcessOutcome(None)
    if job is not None:
        job.attach(
            process,
            termination_grace_seconds=termination_grace_seconds,
            kill_grace_seconds=kill_grace_seconds,
        )

    def settle_process() -> None:
        if job is not None:
            job.terminate()
        else:
            _terminate_and_reap(
                process,
                termination_grace_seconds=termination_grace_seconds,
                kill_grace_seconds=kill_grace_seconds,
            )

    output = bytearray()
    selector: selectors.BaseSelector | None = None
    output_fd: int | None = None
    if capture_limit is not None:
        assert process.stdout is not None
        output_fd = process.stdout.fileno()
        os.set_blocking(output_fd, False)
        selector = selectors.DefaultSelector()
        selector.register(output_fd, selectors.EVENT_READ)
    try:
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
    finally:
        if selector is not None:
            selector.close()
        if process.stdout is not None:
            process.stdout.close()
        if job is not None:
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


def _atomic_write_at(
    directory_fd: int,
    name: str,
    payload: bytes,
    *,
    max_bytes: int,
) -> None:
    if len(payload) > max_bytes:
        raise RequestRejected("result_too_large")
    temporary = f".{name}.{os.urandom(8).hex()}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(temporary, flags, 0o600, dir_fd=directory_fd)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(
            temporary,
            name,
            src_dir_fd=directory_fd,
            dst_dir_fd=directory_fd,
        )
    except BaseException:
        try:
            os.unlink(temporary, dir_fd=directory_fd)
        except FileNotFoundError:
            pass
        raise


def _open_result_parent(root_fd: int, member: str) -> tuple[int, str]:
    parts = PurePosixPath(_validate_member(member)).parts
    current_fd = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            try:
                os.mkdir(part, mode=0o700, dir_fd=current_fd)
                os.fsync(current_fd)
            except FileExistsError:
                pass
            next_fd = _open_directory(part, dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd
        return current_fd, parts[-1]
    except BaseException:
        os.close(current_fd)
        raise


def _remove_tree_at(parent_fd: int, name: str) -> None:
    try:
        directory_fd = _open_directory(name, dir_fd=parent_fd)
    except OSError:
        return
    try:
        for child in os.listdir(directory_fd):
            info = os.stat(child, dir_fd=directory_fd, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode):
                _remove_tree_at(directory_fd, child)
            else:
                os.unlink(child, dir_fd=directory_fd)
    finally:
        os.close(directory_fd)
    os.rmdir(name, dir_fd=parent_fd)


def _publish_result(
    job: AdmittedJobDirectory,
    artifacts: dict[str, bytes],
    manifest: dict[str, object],
) -> None:
    job.verify_binding()
    staging = f".result-{os.urandom(8).hex()}"
    os.mkdir(staging, mode=0o700, dir_fd=job.job_fd)
    staging_fd = _open_directory(staging, dir_fd=job.job_fd)
    try:
        for member, payload in artifacts.items():
            parent_fd, name = _open_result_parent(staging_fd, member)
            try:
                _atomic_write_at(
                    parent_fd,
                    name,
                    payload,
                    max_bytes=MAX_TEX_RESULT_BYTES,
                )
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
        manifest_bytes = json.dumps(
            manifest, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        _atomic_write_at(
            staging_fd,
            "manifest.json",
            manifest_bytes,
            max_bytes=64 * 1024,
        )
        os.fsync(staging_fd)
        job.verify_binding()
        os.replace(
            staging,
            "result",
            src_dir_fd=job.job_fd,
            dst_dir_fd=job.job_fd,
        )
        os.fsync(job.job_fd)
        try:
            job.verify_binding()
        except BaseException:
            _remove_tree_at(job.job_fd, "result")
            os.fsync(job.job_fd)
            raise
    except BaseException:
        try:
            _remove_tree_at(job.job_fd, staging)
        except OSError:
            pass
        raise
    finally:
        os.close(staging_fd)


def _run_mineru(
    configuration: Configuration, request: dict[str, object], job: ActiveJob
) -> tuple[str, str, str | None]:
    if configuration.mineru.executable is None:
        return "unavailable", "mineru_unavailable", None
    job_id = str(request["job_id"])
    deadline = time.monotonic() + float(request["timeout_seconds"])
    with (
        tempfile.TemporaryDirectory(
            prefix=f".work-{job_id}-", dir=configuration.spool_root
        ) as raw_workspace,
        ExitStack() as resources,
    ):
        workspace = Path(raw_workspace)
        source = workspace / "source.pdf"
        try:
            admitted_job = resources.enter_context(
                _materialize_mineru_input(
                    configuration,
                    job_id,
                    source,
                )
            )
        except (OSError, RequestRejected) as exc:
            code = (
                str(exc) if isinstance(exc, RequestRejected) else "source_copy_failed"
            )
            return "rejected", code, None
        output_root = workspace / "output"
        output_root.mkdir(mode=0o700)
        outcome = _run_process(
            (
                configuration.mineru.executable,
                "-p",
                str(source),
                "-o",
                str(output_root),
                "-m",
                "auto",
                "-b",
                "hybrid-engine",
                "--effort",
                "medium",
            ),
            cwd=workspace,
            environment=_mineru_environment(workspace),
            deadline=deadline,
            job=job,
            workspace_limit_root=output_root,
            max_workspace_bytes=MAX_TEX_RESULT_BYTES,
            max_workspace_files=MAX_TEX_RESULT_MEMBERS,
            termination_grace_seconds=MINERU_TERMINATION_GRACE_SECONDS,
            kill_grace_seconds=MINERU_KILL_GRACE_SECONDS,
        )
        if outcome.cancelled:
            return "cancelled", "job_cancelled", None
        if outcome.timed_out:
            return "timed_out", "deadline_exceeded", None
        if outcome.output_limited:
            return "failed", "mineru_result_too_large", None
        if outcome.returncode is None:
            return "unavailable", "mineru_unavailable", None
        if outcome.returncode != 0:
            return "failed", "mineru_failed", None
        artifact_root = output_root / "source" / "hybrid_auto"
        markdown_path = artifact_root / "source.md"
        content_list_path = artifact_root / "source_content_list_v2.json"
        if not _is_regular_file(markdown_path) or not _is_regular_file(
            content_list_path
        ):
            return "failed", "mineru_result_missing", None
        if markdown_path.stat().st_size > MAX_MINERU_MARKDOWN_BYTES:
            return "failed", "mineru_result_too_large", None
        if content_list_path.stat().st_size > MAX_MINERU_CONTENT_LIST_BYTES:
            return "failed", "mineru_result_too_large", None
        try:
            markdown = _read_regular_bounded(
                markdown_path,
                max_bytes=MAX_MINERU_MARKDOWN_BYTES,
            )
            content_list = _read_regular_bounded(
                content_list_path,
                max_bytes=MAX_MINERU_CONTENT_LIST_BYTES,
            )
        except (OSError, RequestRejected):
            return "failed", "mineru_result_malformed", None
        try:
            published = job.publish_result(
                lambda: _publish_result(
                    admitted_job,
                    {
                        "source.md": markdown,
                        "source_content_list_v2.json": content_list,
                    },
                    {
                        "operation": "mineru",
                        "status": "succeeded",
                        "artifacts": [
                            "result/source.md",
                            "result/source_content_list_v2.json",
                        ],
                    },
                )
            )
        except (OSError, RequestRejected):
            return "failed", "result_publish_failed", None
        if not published:
            return "cancelled", "job_cancelled", None
    return "succeeded", "mineru_succeeded", "result/manifest.json"


def _collect_aux_artifacts(
    workspace: Path,
) -> tuple[dict[str, bytes], list[dict[str, str]]]:
    artifacts: dict[str, bytes] = {}
    descriptions: list[dict[str, str]] = []
    total = 0
    for path in sorted(workspace.rglob("*")):
        if path.is_symlink():
            raise RequestRejected("unsafe_tex_result")
        if not path.is_file() or path.suffix.lower() not in {".aux", ".fls"}:
            continue
        relative = path.relative_to(workspace).as_posix()
        member = f"artifacts/{relative}"
        payload = _read_regular_bounded(path, max_bytes=MAX_TEX_RESULT_BYTES)
        total += len(payload)
        if len(artifacts) >= MAX_TEX_RESULT_MEMBERS or total > MAX_TEX_RESULT_BYTES:
            raise RequestRejected("tex_result_too_large")
        artifacts[member] = payload
        descriptions.append(
            {
                "kind": path.suffix.lower().removeprefix("."),
                "source_member": relative,
                "result_member": f"result/{member}",
            }
        )
    return artifacts, descriptions


def _load_compile_manifest(
    artifact_job: AdmittedJobDirectory,
    *,
    artifact_job_id: str,
    artifact_id: str,
    target_member: str,
) -> dict[str, object]:
    value = _loads_strict(
        _read_member_at(
            artifact_job.job_fd, "result/manifest.json", max_bytes=64 * 1024
        )
    )
    manifest = _require_exact_object(
        value,
        required={
            "operation",
            "status",
            "phase",
            "target_member",
            "execution_source_root",
            "artifact_id",
            "return_code",
            "artifacts",
            "queries",
        },
    )
    if (
        manifest["operation"] != "tex"
        or manifest["status"] != "succeeded"
        or manifest["phase"] != "synctex_compile"
        or manifest["target_member"] != target_member
        or manifest["artifact_id"] != artifact_id
        or type(manifest["return_code"]) is not int
        or manifest["queries"] != []
    ):
        raise RequestRejected("artifact_mismatch")
    execution_root = manifest["execution_source_root"]
    if not isinstance(execution_root, str):
        raise RequestRejected("artifact_mismatch")
    expected_fragment = f"/.work-{artifact_job_id}-"
    if expected_fragment not in execution_root or not execution_root.endswith(
        "/source"
    ):
        raise RequestRejected("artifact_mismatch")
    if not isinstance(manifest["artifacts"], list):
        raise RequestRejected("artifact_mismatch")
    return manifest


def _copy_retained_synctex_artifacts(
    artifact_job: AdmittedJobDirectory,
    manifest: dict[str, object],
    *,
    artifact_job_id: str,
    source_workspace: Path,
    target_member: str,
) -> tuple[Path, Path]:
    target_relative = PurePosixPath(target_member)
    expected = {
        "pdf": target_relative.with_suffix(".pdf").as_posix(),
        "synctex": {
            target_relative.with_suffix(".synctex").as_posix(),
            target_relative.with_suffix(".synctex.gz").as_posix(),
        },
    }
    selected: dict[str, tuple[str, str]] = {}
    artifacts = manifest["artifacts"]
    assert isinstance(artifacts, list)
    for raw_reference in artifacts:
        reference = _require_exact_object(
            raw_reference, required={"kind", "source_member", "result_member"}
        )
        kind = reference["kind"]
        if kind not in {"pdf", "synctex"}:
            continue
        source_member = _validate_member(reference["source_member"])
        result_member = _validate_member(reference["result_member"])
        if not result_member.startswith("result/artifacts/"):
            raise RequestRejected("artifact_mismatch")
        if kind == "pdf" and source_member != expected["pdf"]:
            raise RequestRejected("artifact_mismatch")
        if kind == "synctex" and source_member not in expected["synctex"]:
            raise RequestRejected("artifact_mismatch")
        if kind in selected:
            raise RequestRejected("artifact_mismatch")
        selected[kind] = (source_member, result_member)
    if set(selected) != {"pdf", "synctex"}:
        raise RequestRejected("artifact_mismatch")
    paths: dict[str, Path] = {}
    limits = {"pdf": 64 * 1024 * 1024, "synctex": 16 * 1024 * 1024}
    for kind, (source_member, result_member) in selected.items():
        payload = _read_member_at(
            artifact_job.job_fd,
            result_member,
            max_bytes=limits[kind],
        )
        destination = source_workspace.joinpath(*PurePosixPath(source_member).parts)
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _write_private_file(destination, payload)
        paths[kind] = destination
    return paths["pdf"], paths["synctex"]


def _validate_query_spelling(
    query: dict[str, object],
    *,
    execution_source_root: str,
    target_member: str,
) -> None:
    spelling = str(query["recorder_spelling"])
    recorded_root = Path(execution_source_root)
    recorded_cwd = recorded_root.joinpath(*PurePosixPath(target_member).parent.parts)
    raw_path = Path(spelling)
    candidate = raw_path if raw_path.is_absolute() else recorded_cwd / raw_path
    normalized = Path(os.path.normpath(candidate))
    try:
        relative = normalized.relative_to(recorded_root).as_posix()
    except ValueError as exc:
        raise RequestRejected("query_source_mismatch") from exc
    if relative != query["source_member"]:
        raise RequestRejected("query_source_mismatch")


def _run_synctex_query(
    configuration: Configuration, request: dict[str, object], job: ActiveJob
) -> tuple[str, str, str | None]:
    if configuration.synctex.executable is None:
        return "unavailable", "synctex_unavailable", None
    job_id = str(request["job_id"])
    artifact_job_id = str(request["artifact_job_id"])
    artifact_id = str(request["artifact_id"])
    target_member = str(request["target_member"])
    deadline = time.monotonic() + float(request["timeout_seconds"])
    with (
        tempfile.TemporaryDirectory(
            prefix=f".work-{job_id}-", dir=configuration.spool_root
        ) as raw_workspace,
        ExitStack() as resources,
    ):
        workspace = Path(raw_workspace)
        source_workspace = workspace / "source"
        source_workspace.mkdir(mode=0o700)
        try:
            admitted_query = resources.enter_context(
                _admit_query_job(configuration, job_id)
            )
            admitted_artifact = resources.enter_context(
                _materialize_tex_input(
                    configuration,
                    artifact_job_id,
                    source_workspace,
                    target_member=target_member,
                    allow_result=True,
                )
            )
            manifest = _load_compile_manifest(
                admitted_artifact,
                artifact_job_id=artifact_job_id,
                artifact_id=artifact_id,
                target_member=target_member,
            )
            pdf_path, _synctex_path = _copy_retained_synctex_artifacts(
                admitted_artifact,
                manifest,
                artifact_job_id=artifact_job_id,
                source_workspace=source_workspace,
                target_member=target_member,
            )
        except (OSError, RequestRejected) as exc:
            return (
                "rejected",
                (
                    str(exc)
                    if isinstance(exc, RequestRejected)
                    else "artifact_unavailable"
                ),
                None,
            )
        target = source_workspace.joinpath(*PurePosixPath(target_member).parts)
        target_cwd = target.parent
        execution_root = str(manifest["execution_source_root"])
        artifacts: dict[str, bytes] = {}
        query_descriptions: list[dict[str, object]] = []
        for query_index, query in enumerate(request["queries"]):
            assert isinstance(query, dict)
            try:
                _validate_query_spelling(
                    query,
                    execution_source_root=execution_root,
                    target_member=target_member,
                )
            except RequestRejected as exc:
                return "rejected", str(exc), None
            source_path = source_workspace.joinpath(
                *PurePosixPath(str(query["source_member"])).parts
            )
            if not _is_regular_file(source_path):
                return "rejected", "query_source_not_found", None
            outcome = _run_process(
                (
                    configuration.synctex.executable,
                    "view",
                    "-i",
                    f"{query['line']}:1:{query['recorder_spelling']}",
                    "-o",
                    pdf_path.name,
                ),
                cwd=target_cwd,
                environment=_scrubbed_tex_environment(workspace),
                deadline=deadline,
                job=job,
                capture_limit=MAX_SYNCTEX_QUERY_OUTPUT_BYTES,
            )
            if outcome.cancelled:
                return "cancelled", "job_cancelled", None
            if outcome.timed_out:
                return "timed_out", "deadline_exceeded", None
            if outcome.output_limited:
                return "failed", "synctex_output_too_large", None
            if outcome.returncode is None:
                return "unavailable", "synctex_unavailable", None
            query_member = f"queries/{query_index:04d}.txt"
            artifacts[query_member] = outcome.output
            query_descriptions.append(
                {
                    "object_id": str(query["object_id"]),
                    "result_member": f"result/{query_member}",
                    "return_code": outcome.returncode,
                }
            )
        try:
            published = job.publish_result(
                lambda: _publish_result(
                    admitted_query,
                    artifacts,
                    {
                        "operation": "tex",
                        "status": "succeeded",
                        "phase": "synctex_query",
                        "target_member": target_member,
                        "execution_source_root": str(source_workspace),
                        "artifact_id": artifact_id,
                        "return_code": 0,
                        "artifacts": [],
                        "queries": query_descriptions,
                    },
                )
            )
        except (OSError, RequestRejected):
            return "failed", "result_publish_failed", None
        if not published:
            return "cancelled", "job_cancelled", None
    return "succeeded", "tex_succeeded", "result/manifest.json"


def _run_tex(
    configuration: Configuration, request: dict[str, object], job: ActiveJob
) -> tuple[str, str, str | None]:
    if request["phase"] == "synctex_query":
        return _run_synctex_query(configuration, request, job)
    engine_name = str(request["engine"])
    capability = (
        configuration.pdflatex if engine_name == "pdflatex" else configuration.lualatex
    )
    if capability.executable is None:
        return "unavailable", "tex_engine_unavailable", None
    if (
        request["phase"] == "synctex_compile"
        and configuration.synctex.executable is None
    ):
        return "unavailable", "synctex_unavailable", None
    job_id = str(request["job_id"])
    deadline = time.monotonic() + float(request["timeout_seconds"])
    with (
        tempfile.TemporaryDirectory(
            prefix=f".work-{job_id}-", dir=configuration.spool_root
        ) as raw_workspace,
        ExitStack() as resources,
    ):
        workspace = Path(raw_workspace)
        source_workspace = workspace / "source"
        source_workspace.mkdir(mode=0o700)
        try:
            admitted_job = resources.enter_context(
                _materialize_tex_input(
                    configuration,
                    job_id,
                    source_workspace,
                    target_member=str(request["target_member"]),
                )
            )
        except (OSError, RequestRejected) as exc:
            code = (
                str(exc) if isinstance(exc, RequestRejected) else "source_copy_failed"
            )
            return "rejected", code, None
        target = source_workspace.joinpath(
            *PurePosixPath(str(request["target_member"])).parts
        )
        target_cwd = target.parent
        args = [
            capability.executable,
            "-interaction=nonstopmode",
            "-file-line-error",
            "-recorder",
        ]
        if request["phase"] == "aux":
            args.append("-draftmode")
        else:
            args.append("-synctex=1")
        args.extend(("-no-shell-escape", target.name))
        outcome = _run_process(
            tuple(args),
            cwd=target_cwd,
            environment=_scrubbed_tex_environment(workspace),
            deadline=deadline,
            job=job,
            workspace_limit_root=source_workspace,
            max_workspace_bytes=MAX_TEX_TOTAL_BYTES + MAX_TEX_RESULT_BYTES,
            max_workspace_files=MAX_TEX_MEMBERS + 512,
        )
        if outcome.cancelled:
            return "cancelled", "job_cancelled", None
        if outcome.timed_out:
            return "timed_out", "deadline_exceeded", None
        if outcome.output_limited:
            return "failed", "tex_result_too_large", None
        if outcome.returncode is None:
            return "unavailable", "tex_engine_unavailable", None
        # TeX can produce useful AUX or SyncTeX artifacts after a non-zero exit.
        try:
            if request["phase"] == "aux":
                artifacts, artifact_descriptions = _collect_aux_artifacts(
                    source_workspace
                )
                if not artifacts:
                    return "failed", "tex_result_missing", None
                query_descriptions: list[dict[str, str]] = []
            else:
                pdf_path = target.with_suffix(".pdf")
                synctex_path = target.with_suffix(".synctex.gz")
                if not _is_regular_file(synctex_path):
                    synctex_path = target.with_suffix(".synctex")
                if not _is_regular_file(pdf_path) or not _is_regular_file(synctex_path):
                    return "failed", "tex_result_missing", None
                if pdf_path.stat().st_size > 64 * 1024 * 1024:
                    return "failed", "tex_result_too_large", None
                if synctex_path.stat().st_size > 16 * 1024 * 1024:
                    return "failed", "tex_result_too_large", None
                pdf_relative = pdf_path.relative_to(source_workspace).as_posix()
                synctex_relative = synctex_path.relative_to(source_workspace).as_posix()
                artifacts, artifact_descriptions = _collect_aux_artifacts(
                    source_workspace
                )
                artifacts.update(
                    {
                        f"artifacts/{pdf_relative}": _read_regular_bounded(
                            pdf_path,
                            max_bytes=64 * 1024 * 1024,
                        ),
                        f"artifacts/{synctex_relative}": _read_regular_bounded(
                            synctex_path,
                            max_bytes=16 * 1024 * 1024,
                        ),
                    }
                )
                artifact_descriptions.extend(
                    [
                        {
                            "kind": "pdf",
                            "source_member": pdf_relative,
                            "result_member": f"result/artifacts/{pdf_relative}",
                        },
                        {
                            "kind": "synctex",
                            "source_member": synctex_relative,
                            "result_member": f"result/artifacts/{synctex_relative}",
                        },
                    ]
                )
                query_descriptions = []
            artifact_id = (
                secrets.token_hex(16) if request["phase"] == "synctex_compile" else None
            )
            published = job.publish_result(
                lambda: _publish_result(
                    admitted_job,
                    artifacts,
                    {
                        "operation": "tex",
                        "status": "succeeded",
                        "phase": request["phase"],
                        "target_member": request["target_member"],
                        "execution_source_root": str(source_workspace),
                        "artifact_id": artifact_id,
                        "return_code": outcome.returncode,
                        "artifacts": artifact_descriptions,
                        "queries": query_descriptions,
                    },
                )
            )
        except (OSError, RequestRejected):
            return "failed", "result_publish_failed", None
        if not published:
            return "cancelled", "job_cancelled", None
    return "succeeded", "tex_succeeded", "result/manifest.json"


def _loads_strict(payload: bytes) -> object:
    def object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        value: dict[str, object] = {}
        for key, item in pairs:
            if key in value:
                raise RequestRejected("duplicate_json_member")
            value[key] = item
        return value

    def reject_constant(_value: str) -> object:
        raise RequestRejected("malformed_json")

    try:
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=object_pairs,
            parse_constant=reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise RequestRejected("malformed_json") from exc


def _version_from_output(output: bytes) -> str | None:
    text = output.decode("utf-8", errors="replace").replace("\r", "\n")
    match = _VERSION_RE.search(text)
    return match.group(1)[:128] if match is not None else None


def _probe_tool(
    executable: str | None, *, environment: dict[str, str]
) -> ToolCapability:
    if executable is None:
        return ToolCapability(None, None)
    with tempfile.TemporaryDirectory(
        prefix="math-reader-host-tool-probe-"
    ) as workspace:
        outcome = _run_process(
            (executable, "--version"),
            cwd=Path(workspace),
            environment=environment,
            deadline=time.monotonic() + 5.0,
            capture_limit=MAX_VERSION_OUTPUT_BYTES,
        )
    version = _version_from_output(outcome.output)
    if (
        outcome.returncode != 0
        or outcome.timed_out
        or outcome.output_limited
        or version is None
    ):
        return ToolCapability(None, None)
    return ToolCapability(executable, version)


def _configured_mineru(raw_value: str, *, search_path: str | None) -> str | None:
    if not raw_value:
        return shutil.which("mineru", path=search_path)
    selected = Path(raw_value)
    if not selected.is_absolute() or not _is_regular_file(selected):
        raise ConfigurationError(
            "MATH_READER_HOST_TOOL_MINERU_EXECUTABLE must be an absolute executable file"
        )
    if not os.access(selected, os.X_OK):
        raise ConfigurationError(
            "MATH_READER_HOST_TOOL_MINERU_EXECUTABLE must be an absolute executable file"
        )
    return str(selected)


def _recover_stale_spool(
    spool_root: Path,
    *,
    stale_after_seconds: float = STALE_JOB_SECONDS,
    now: float | None = None,
    active_job_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    """Remove abandoned input/result/work staging left across agent restarts."""

    selected_now = time.time() if now is None else now
    removed: list[str] = []
    for child in spool_root.iterdir():
        try:
            info = child.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
            continue
        name = child.name
        staging_match = _STAGING_JOB_RE.match(name)
        is_job = _JOB_ID_RE.fullmatch(name) is not None
        if not is_job and staging_match is None:
            continue
        owning_job_id = name if is_job else staging_match.group(1)
        if owning_job_id in active_job_ids:
            continue
        if selected_now - info.st_mtime >= stale_after_seconds:
            shutil.rmtree(child)
            removed.append(name)
            continue
        if not is_job:
            continue
        for staging in child.iterdir():
            try:
                staging_info = staging.lstat()
            except FileNotFoundError:
                continue
            if (
                staging.name.startswith(".result-")
                and stat.S_ISDIR(staging_info.st_mode)
                and not stat.S_ISLNK(staging_info.st_mode)
                and selected_now - staging_info.st_mtime >= stale_after_seconds
            ):
                shutil.rmtree(staging)
                removed.append(f"{name}/{staging.name}")
    return tuple(sorted(removed))


def load_configuration(environment: dict[str, str] | None = None) -> Configuration:
    selected = os.environ if environment is None else environment
    bind = selected.get("MATH_READER_HOST_TOOL_BIND", DEFAULT_BIND).strip()
    if not bind or any(character.isspace() for character in bind):
        raise ConfigurationError("host-tool bind address is invalid")
    try:
        port = int(selected.get("MATH_READER_HOST_TOOL_PORT", str(DEFAULT_PORT)))
    except ValueError as exc:
        raise ConfigurationError("host-tool port is invalid") from exc
    if not 1 <= port <= 65_535:
        raise ConfigurationError("host-tool port is invalid")
    token = selected.get("MATH_READER_HOST_TOOL_TOKEN", "")
    if not 32 <= len(token) <= 512 or any(
        ord(character) < 0x21 or ord(character) > 0x7E for character in token
    ):
        raise ConfigurationError("host-tool authentication token is invalid")
    raw_spool = selected.get("MATH_READER_HOST_TOOL_SPOOL_ROOT", "")
    spool_root = Path(raw_spool)
    if not raw_spool or not spool_root.is_absolute():
        raise ConfigurationError("host-tool spool root must be absolute")
    spool_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory_flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        directory_flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        directory_flags |= os.O_NOFOLLOW
    try:
        spool_fd = os.open(spool_root, directory_flags)
    except OSError as exc:
        raise ConfigurationError(
            "host-tool spool root must be a real directory"
        ) from exc
    try:
        os.fchmod(spool_fd, 0o700)
        spool_info = os.fstat(spool_fd)
        if not stat.S_ISDIR(spool_info.st_mode) or spool_info.st_mode & 0o077:
            raise ConfigurationError("host-tool spool root must be private")
    finally:
        os.close(spool_fd)
    _recover_stale_spool(spool_root)

    mineru_executable = _configured_mineru(
        selected.get("MATH_READER_HOST_TOOL_MINERU_EXECUTABLE", ""),
        search_path=selected.get("PATH"),
    )
    probe_workspace = Path(tempfile.gettempdir())
    mineru_environment = {
        "PATH": selected.get("PATH", _SAFE_PATH),
        "HOME": selected.get("HOME", str(probe_workspace)),
        "TMPDIR": str(probe_workspace),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
    }
    tex_environment = _scrubbed_tex_environment(probe_workspace)
    mineru = _probe_tool(mineru_executable, environment=mineru_environment)
    pdflatex = _probe_tool(
        shutil.which("pdflatex", path=selected.get("PATH")), environment=tex_environment
    )
    lualatex = _probe_tool(
        shutil.which("lualatex", path=selected.get("PATH")), environment=tex_environment
    )
    synctex = _probe_tool(
        shutil.which("synctex", path=selected.get("PATH")), environment=tex_environment
    )
    return Configuration(
        bind, port, token, spool_root, mineru, pdflatex, lualatex, synctex
    )


class HostToolRequestHandler(BaseHTTPRequestHandler):
    server: "HostToolServer"
    protocol_version = "HTTP/1.1"

    def log_message(self, _format: str, *_args: object) -> None:
        # Paths, request bodies, tool output, and credentials never enter logs.
        return

    def _authorized(self) -> bool:
        expected = f"Bearer {self.server.configuration.token}"
        supplied = self.headers.get("Authorization", "")
        return hmac.compare_digest(supplied.encode(), expected.encode())

    def _send(self, status: HTTPStatus, payload: dict[str, object]) -> None:
        body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode(
            "ascii"
        )
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: HTTPStatus, code: str) -> None:
        self._send(
            status,
            {"protocol_version": PROTOCOL_VERSION, "status": "rejected", "code": code},
        )

    def _authenticate(self) -> bool:
        if self._authorized():
            return True
        self._error(HTTPStatus.UNAUTHORIZED, "invalid_authentication")
        return False

    def _read_json(self) -> object:
        if self.headers.get("Transfer-Encoding") is not None:
            raise RequestRejected("invalid_http_body")
        content_type = (
            self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        )
        if content_type != "application/json":
            raise RequestRejected("invalid_content_type")
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise RequestRejected("invalid_http_body")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise RequestRejected("invalid_http_body") from exc
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise RequestRejected("request_too_large")
        self.connection.settimeout(10.0)
        payload = self.rfile.read(length)
        if len(payload) != length:
            raise RequestRejected("invalid_http_body")
        return _loads_strict(payload)

    def do_GET(self) -> None:  # noqa: N802
        if not self._authenticate():
            return
        if self.path == "/v1/health":
            self._send(
                HTTPStatus.OK,
                {"protocol_version": PROTOCOL_VERSION, "status": "ok"},
            )
            return
        if self.path == "/v1/capabilities":
            configuration = self.server.configuration
            self._send(
                HTTPStatus.OK,
                {
                    "protocol_version": PROTOCOL_VERSION,
                    "status": "ok",
                    "mineru": configuration.mineru.response(),
                    "tex": {
                        "pdflatex": configuration.pdflatex.response(),
                        "lualatex": configuration.lualatex.response(),
                        "synctex": configuration.synctex.response(),
                    },
                },
            )
            return
        self._error(HTTPStatus.NOT_FOUND, "unknown_endpoint")

    def do_POST(self) -> None:  # noqa: N802
        if not self._authenticate():
            return
        try:
            value = self._read_json()
            if self.path == "/v1/jobs/mineru":
                request = _parse_mineru_request(value)
                self._handle_job(request, "mineru")
                return
            if self.path == "/v1/jobs/tex":
                request = _parse_tex_request(value)
                self._handle_job(request, "tex")
                return
            cancel_match = _CANCEL_PATH_RE.fullmatch(self.path)
            if cancel_match is not None:
                _parse_cancel_request(value)
                job_id = cancel_match.group(1)
                status = self.server.registry.cancel(job_id)
                code = {
                    "cancelled": "job_cancelled",
                    "not_active": "job_not_active",
                    "unknown": "job_unknown",
                }[status]
                self._send(
                    HTTPStatus.OK,
                    {
                        "protocol_version": PROTOCOL_VERSION,
                        "job_id": job_id,
                        "status": status,
                        "code": code,
                    },
                )
                return
            self._error(HTTPStatus.NOT_FOUND, "unknown_endpoint")
        except RequestRejected as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except ProcessReapError:
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "process_reap_failed")
        except (ConnectionError, TimeoutError, OSError):
            self.close_connection = True

    def _handle_job(self, request: dict[str, object], operation: str) -> None:
        job_id = str(request["job_id"])
        admission = self.server.registry.begin(job_id)
        if admission.status == "pre_cancelled":
            self._send(
                HTTPStatus.OK,
                {
                    "protocol_version": PROTOCOL_VERSION,
                    "job_id": job_id,
                    "status": "cancelled",
                    "code": "job_cancelled",
                    "result_member": None,
                },
            )
            return
        if admission.status == "duplicate":
            self._send(
                HTTPStatus.CONFLICT,
                {
                    "protocol_version": PROTOCOL_VERSION,
                    "job_id": job_id,
                    "status": "rejected",
                    "code": "job_already_seen",
                    "result_member": None,
                },
            )
            return
        active = admission.job
        assert active is not None
        try:
            if operation == "mineru":
                status, code, result_member = _run_mineru(
                    self.server.configuration, request, active
                )
            else:
                status, code, result_member = _run_tex(
                    self.server.configuration, request, active
                )
        except ProcessReapError:
            status, code, result_member = "failed", "process_reap_failed", None
        except Exception:
            status, code, result_member = "failed", "internal_error", None
        finally:
            status = active.complete(status)
            if active.reap_failed.is_set():
                status, code, result_member = "failed", "process_reap_failed", None
            elif status == "cancelled":
                code, result_member = "job_cancelled", None
            elif status == "succeeded":
                code = f"{operation}_succeeded"
                result_member = "result/manifest.json"
            self.server.registry.finish(active)
        self._send(
            HTTPStatus.OK,
            {
                "protocol_version": PROTOCOL_VERSION,
                "job_id": job_id,
                "status": status,
                "code": code,
                "result_member": result_member,
            },
        )


class HostToolServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, configuration: Configuration) -> None:
        self.configuration = configuration
        self.registry = JobRegistry()
        super().__init__(
            (configuration.bind, configuration.port), HostToolRequestHandler
        )

    def server_close(self) -> None:
        self.registry.cancel_all()
        super().server_close()


def main() -> int:
    try:
        configuration = load_configuration()
        server = HostToolServer(configuration)
    except (ConfigurationError, OSError):
        return 2

    def stop(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
