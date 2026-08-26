"""Bounded launcher-owned logs for one local-development run."""

from __future__ import annotations

import codecs
from datetime import UTC, datetime, timedelta
from io import StringIO
import os
from pathlib import Path
import re
import select
import shutil
import sys
from threading import Event, Lock, Thread
import time
from types import TracebackType
from typing import BinaryIO, TextIO
from uuid import uuid4


DEFAULT_LOG_MAX_BYTES = 2 * 1024 * 1024
DEFAULT_LOG_BACKUP_COUNT = 2
DEFAULT_LOG_MAX_RUNS = 10
DEFAULT_LOG_MAX_AGE = timedelta(days=7)
_CAPTURE_POLL_INTERVAL_SECONDS = 0.05
_CAPTURE_CONSTRUCTION_ABORT_TIMEOUT_SECONDS = 1.0

_RUN_ID_PATTERN = re.compile(r"^\d{8}T\d{6}\.\d{6}Z-[0-9a-f]{32}$")
_COMPONENT_FILENAMES = {
    "launcher": "launcher.log",
    "backend": "backend.log",
    "frontend": "frontend.log",
    "celery-worker": "celery-worker.log",
    "external-source-worker": "external-source-worker.log",
}


class LocalDevLogError(RuntimeError):
    """Local-development log creation, capture, or cleanup failed safely."""


def _write_terminal_nowait(terminal: TextIO, text: str) -> None:
    """Write to an owned terminal without allowing backpressure to block capture."""

    if isinstance(terminal, StringIO):
        terminal.write(text)
        terminal.flush()
        return
    try:
        file_descriptor = terminal.fileno()
    except (AttributeError, OSError):
        return
    payload = memoryview(text.encode("utf-8"))
    was_blocking = os.get_blocking(file_descriptor)
    try:
        if was_blocking:
            os.set_blocking(file_descriptor, False)
        while payload:
            try:
                written = os.write(file_descriptor, payload)
            except BlockingIOError:
                return
            if written <= 0:
                return
            payload = payload[written:]
    finally:
        if was_blocking:
            os.set_blocking(file_descriptor, True)


class _BoundedRotatingTextFile:
    """Small synchronous UTF-8 sink retaining the newest bounded segments."""

    def __init__(self, path: Path, *, max_bytes: int, backup_count: int) -> None:
        if max_bytes < 4:
            raise ValueError("max_bytes must fit one UTF-8 code point.")
        if backup_count < 0:
            raise ValueError("backup_count must be non-negative.")
        self.path = path
        self.max_bytes = max_bytes
        self.backup_count = backup_count
        self._lock = Lock()
        self._stream = path.open("ab", buffering=0)
        self._size = path.stat().st_size

    def write(self, text: str) -> None:
        with self._lock:
            self._write_locked(text)

    def write_before(self, text: str, deadline: float) -> bool:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not self._lock.acquire(timeout=remaining):
            return False
        try:
            self._write_locked(text)
        finally:
            self._lock.release()
        return True

    def _write_locked(self, text: str) -> None:
        remaining = text.encode("utf-8")
        while remaining:
            available = self.max_bytes - self._size
            if available <= 0:
                self._rotate()
                available = self.max_bytes
            cut = min(available, len(remaining))
            # Keep every segment independently valid UTF-8. If a byte cap
            # lands inside a multibyte sequence, rotate before that code point.
            while cut and cut < len(remaining) and remaining[cut] & 0xC0 == 0x80:
                cut -= 1
            if cut == 0:
                self._rotate()
                continue
            payload = remaining[:cut]
            self._stream.write(payload)
            self._size += len(payload)
            remaining = remaining[cut:]

    def close(self) -> None:
        with self._lock:
            self._stream.close()

    def _rotate(self) -> None:
        self._stream.close()
        if self.backup_count == 0:
            self.path.unlink(missing_ok=True)
        else:
            oldest = self.path.with_name(f"{self.path.name}.{self.backup_count}")
            oldest.unlink(missing_ok=True)
            for index in range(self.backup_count - 1, 0, -1):
                source = self.path.with_name(f"{self.path.name}.{index}")
                if source.exists():
                    os.replace(
                        source,
                        self.path.with_name(f"{self.path.name}.{index + 1}"),
                    )
            if self.path.exists():
                os.replace(self.path, self.path.with_name(f"{self.path.name}.1"))
        self._stream = self.path.open("ab", buffering=0)
        self._size = 0


class ChildOutputCapture:
    """Concurrent stdout/stderr drains for one exact launcher-owned child."""

    def __init__(
        self,
        *,
        component: str,
        sink: _BoundedRotatingTextFile,
        stdout_pipe: BinaryIO,
        stderr_pipe: BinaryIO,
        terminal_stdout: TextIO,
        terminal_stderr: TextIO,
        terminal_lock: Lock,
    ) -> None:
        self.component = component
        self._sink = sink
        self._terminal_lock = terminal_lock
        self._terminal_stderr = terminal_stderr
        self._pipes = (stdout_pipe, stderr_pipe)
        self._retire_requested = Event()
        self._errors: list[Exception] = []
        self._error_lock = Lock()
        self._threads = (
            Thread(
                target=self._drain,
                args=(stdout_pipe, terminal_stdout),
                name=f"dev-log-{component}-stdout",
                daemon=True,
            ),
            Thread(
                target=self._drain,
                args=(stderr_pipe, terminal_stderr),
                name=f"dev-log-{component}-stderr",
                daemon=True,
            ),
        )
        started_threads: list[Thread] = []
        try:
            for thread in self._threads:
                thread.start()
                started_threads.append(thread)
        except BaseException as setup_failure:
            self._retire_requested.set()
            for pipe in self._pipes:
                try:
                    pipe.close()
                except Exception:  # noqa: BLE001 - preserve setup control flow
                    pass
            deadline = time.monotonic() + _CAPTURE_CONSTRUCTION_ABORT_TIMEOUT_SECONDS
            for thread in started_threads:
                try:
                    thread.join(max(0.0, deadline - time.monotonic()))
                except BaseException:
                    pass
            alive = [thread.name for thread in started_threads if thread.is_alive()]
            if alive:
                setup_failure.add_note(
                    "Partially started child output capture could not be retired: "
                    + ", ".join(alive)
                )
            raise

    def finalize(self, timeout: float | None) -> None:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        for thread in self._threads:
            thread.join(
                None if deadline is None else max(0.0, deadline - time.monotonic())
            )
        alive = [thread.name for thread in self._threads if thread.is_alive()]
        if alive:
            raise LocalDevLogError(
                "Child output capture did not settle: " + ", ".join(alive)
            )
        if self._errors:
            details = "; ".join(str(error) for error in self._errors)
            if not self._acquire_terminal(deadline=deadline):
                return
            try:
                _write_terminal_nowait(
                    self._terminal_stderr,
                    f"[dev] Output capture for {self.component} encountered "
                    f"errors: {details}\n",
                )
            except Exception:  # noqa: BLE001 - never replace the child's status
                pass
            finally:
                self._terminal_lock.release()

    def retire(self, timeout: float) -> None:
        """Stop both drains and close their exact pipes within one shared bound."""

        deadline = time.monotonic() + max(0.0, timeout)
        self._retire_requested.set()
        for pipe in self._pipes:
            try:
                pipe.close()
            except Exception:  # noqa: BLE001 - retirement remains best effort
                pass
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        alive = [thread.name for thread in self._threads if thread.is_alive()]
        if alive:
            raise LocalDevLogError(
                "Child output capture could not be retired: " + ", ".join(alive)
            )

    @property
    def settled(self) -> bool:
        return not any(thread.is_alive() for thread in self._threads)

    def _drain(self, pipe: BinaryIO, terminal: TextIO) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            file_descriptor = pipe.fileno()
            while not self._retire_requested.is_set():
                readable, _, _ = select.select(
                    (file_descriptor,),
                    (),
                    (),
                    _CAPTURE_POLL_INTERVAL_SECONDS,
                )
                if not readable:
                    continue
                payload = os.read(file_descriptor, 64 * 1024)
                if not payload:
                    break
                self._emit(decoder.decode(payload), terminal)
            if not self._retire_requested.is_set():
                self._emit(decoder.decode(b"", final=True), terminal)
        except Exception as exc:  # noqa: BLE001 - drain must never strand the child
            if not self._retire_requested.is_set():
                self._remember_error(exc)
        finally:
            try:
                pipe.close()
            except Exception as exc:  # noqa: BLE001
                self._remember_error(exc)

    def _emit(self, text: str, terminal: TextIO) -> None:
        if not text:
            return
        if not self._acquire_terminal():
            return
        try:
            try:
                _write_terminal_nowait(terminal, text)
            except Exception as exc:  # noqa: BLE001
                self._remember_error(exc)
            try:
                self._sink.write(text)
            except Exception as exc:  # noqa: BLE001
                self._remember_error(exc)
        finally:
            self._terminal_lock.release()

    def _acquire_terminal(self, *, deadline: float | None = None) -> bool:
        while not self._retire_requested.is_set():
            wait = _CAPTURE_POLL_INTERVAL_SECONDS
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                wait = min(wait, remaining)
            if self._terminal_lock.acquire(timeout=wait):
                return True
        return False

    def _remember_error(self, error: Exception) -> None:
        with self._error_lock:
            if len(self._errors) < 4:
                self._errors.append(error)


class LocalDevLogRun:
    """One validated run directory and every launcher-owned output sink."""

    def __init__(
        self,
        *,
        logs_root: Path,
        run_id: str,
        terminal_stdout: TextIO,
        terminal_stderr: TextIO,
        max_file_bytes: int,
        backup_count: int,
    ) -> None:
        self.logs_root = logs_root
        self.run_id = run_id
        self.directory = logs_root / run_id
        self._terminal_stdout = terminal_stdout
        self._terminal_stderr = terminal_stderr
        self._terminal_lock = Lock()
        self._max_file_bytes = max_file_bytes
        self._backup_count = backup_count
        self._sinks: dict[str, _BoundedRotatingTextFile] = {}
        self._closed = False

    @classmethod
    def create(
        cls,
        root: Path,
        *,
        terminal_stdout: TextIO | None = None,
        terminal_stderr: TextIO | None = None,
        max_file_bytes: int = DEFAULT_LOG_MAX_BYTES,
        backup_count: int = DEFAULT_LOG_BACKUP_COUNT,
        max_runs: int = DEFAULT_LOG_MAX_RUNS,
        max_age: timedelta = DEFAULT_LOG_MAX_AGE,
        now: datetime | None = None,
    ) -> LocalDevLogRun:
        root = root.resolve(strict=True)
        runtime_directory = root / ".runtime"
        runtime_directory.mkdir(exist_ok=True)
        if runtime_directory.resolve(strict=True) != runtime_directory:
            raise LocalDevLogError(
                "Local-development runtime directory must not be a symlink."
            )
        candidate = runtime_directory / "logs"
        candidate.mkdir(parents=True, exist_ok=True)
        logs_root = candidate.resolve(strict=True)
        if logs_root != candidate:
            raise LocalDevLogError(
                "Local-development logs directory must not be a symlink."
            )
        _validate_logs_root(root=root, logs_root=logs_root)

        created_at = now or datetime.now(UTC)
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=UTC)
        run_id = f"{created_at.astimezone(UTC):%Y%m%dT%H%M%S.%fZ}-{uuid4().hex}"
        if not _RUN_ID_PATTERN.fullmatch(run_id):
            raise AssertionError("Generated local-development run ID is invalid.")
        directory = logs_root / run_id
        directory.mkdir(mode=0o700)
        _prune_runs(
            root=root,
            logs_root=logs_root,
            current_run=directory,
            now=created_at,
            max_runs=max_runs,
            max_age=max_age,
        )
        return cls(
            logs_root=logs_root,
            run_id=run_id,
            terminal_stdout=terminal_stdout or sys.stdout,
            terminal_stderr=terminal_stderr or sys.stderr,
            max_file_bytes=max_file_bytes,
            backup_count=backup_count,
        )

    def write_launcher(self, message: str, *, error: bool = False) -> None:
        text = f"[dev] {message}\n"
        terminal = self._terminal_stderr if error else self._terminal_stdout
        with self._terminal_lock:
            terminal.write(text)
            terminal.flush()
        try:
            self._sink("launcher").write(text)
        except OSError as exc:
            try:
                with self._terminal_lock:
                    self._terminal_stderr.write(
                        f"[dev] Failed to retain launcher output: {exc}\n"
                    )
                    self._terminal_stderr.flush()
            except Exception:  # noqa: BLE001 - preserve launcher exit semantics
                pass

    def write_launcher_best_effort(
        self,
        message: str,
        *,
        error: bool = False,
        timeout: float,
    ) -> None:
        """Retain a capture diagnostic without waiting past one shared deadline."""

        text = f"[dev] {message}\n"
        deadline = time.monotonic() + max(0.0, timeout)
        terminal = self._terminal_stderr if error else self._terminal_stdout
        remaining = max(0.0, deadline - time.monotonic())
        if remaining and self._terminal_lock.acquire(timeout=remaining):
            try:
                _write_terminal_nowait(terminal, text)
            except Exception:  # noqa: BLE001 - the diagnostic is best effort
                pass
            finally:
                self._terminal_lock.release()
        if time.monotonic() >= deadline:
            return
        try:
            self._sink("launcher").write_before(text, deadline)
        except Exception:  # noqa: BLE001 - the diagnostic is best effort
            pass

    def capture_child(
        self,
        component: str,
        *,
        stdout_pipe: BinaryIO,
        stderr_pipe: BinaryIO,
    ) -> ChildOutputCapture:
        return ChildOutputCapture(
            component=component,
            sink=self._sink(component),
            stdout_pipe=stdout_pipe,
            stderr_pipe=stderr_pipe,
            terminal_stdout=self._terminal_stdout,
            terminal_stderr=self._terminal_stderr,
            terminal_lock=self._terminal_lock,
        )

    def close(self) -> None:
        if self._closed:
            return
        errors: list[Exception] = []
        for sink in self._sinks.values():
            try:
                sink.close()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
        self._closed = True
        if errors:
            raise LocalDevLogError(
                "Failed to close local-development logs: "
                + "; ".join(str(error) for error in errors)
            )

    def __enter__(self) -> LocalDevLogRun:
        return self

    def __exit__(
        self,
        _exception_type: type[BaseException] | None,
        _exception: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _sink(self, component: str) -> _BoundedRotatingTextFile:
        if component not in _COMPONENT_FILENAMES:
            raise LocalDevLogError(f"Unknown local-development component: {component}")
        sink = self._sinks.get(component)
        if sink is None:
            sink = _BoundedRotatingTextFile(
                self.directory / _COMPONENT_FILENAMES[component],
                max_bytes=self._max_file_bytes,
                backup_count=self._backup_count,
            )
            self._sinks[component] = sink
        return sink


def is_valid_run_id(value: str) -> bool:
    return _RUN_ID_PATTERN.fullmatch(value) is not None


def _validate_logs_root(*, root: Path, logs_root: Path) -> None:
    home = Path.home().resolve()
    filesystem_root = Path(logs_root.anchor)
    if logs_root in {root, home, filesystem_root}:
        raise LocalDevLogError("Refusing unsafe local-development logs root.")
    if not logs_root.is_relative_to(root):
        raise LocalDevLogError(
            "Local-development logs must resolve beneath the repository root."
        )
    if logs_root != root / ".runtime" / "logs":
        raise LocalDevLogError(
            "Local-development pruning is restricted to .runtime/logs."
        )


def _prune_runs(
    *,
    root: Path,
    logs_root: Path,
    current_run: Path,
    now: datetime,
    max_runs: int,
    max_age: timedelta,
) -> None:
    if max_runs < 1:
        raise ValueError("max_runs must retain the current launch.")
    if max_age <= timedelta(0):
        raise ValueError("max_age must be positive.")
    _validate_logs_root(root=root, logs_root=logs_root)
    cutoff = now.timestamp() - max_age.total_seconds()
    candidates: list[tuple[Path, float]] = []
    for path in logs_root.iterdir():
        if path == current_run or path.is_symlink() or not path.is_dir():
            continue
        if not _RUN_ID_PATTERN.fullmatch(path.name):
            continue
        resolved = path.resolve(strict=True)
        if resolved.parent != logs_root:
            continue
        candidates.append((path, path.stat().st_mtime))

    expired = {path for path, modified in candidates if modified < cutoff}
    retained = sorted(
        ((path, modified) for path, modified in candidates if path not in expired),
        key=lambda item: (item[1], item[0].name),
        reverse=True,
    )
    over_count = {path for path, _modified in retained[max_runs - 1 :]}
    for path in sorted(expired | over_count, key=lambda candidate: candidate.name):
        resolved = path.resolve(strict=True)
        if path.is_symlink() or resolved.parent != logs_root:
            continue
        shutil.rmtree(resolved)
