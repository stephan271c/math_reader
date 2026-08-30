#!/usr/bin/env python3
"""Exact process-ownership records for the production launcher.

This module intentionally knows about only the two historical processes that the
launcher may signal.  It is not a generic PID-file or process-discovery utility.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time


_RECORD_VERSION = 1
_RECORD_KEYS = {"version", "pid", "start_token", "executable", "script", "cwd"}


class OwnershipError(RuntimeError):
    """A live process could not be proven to belong to this installation."""


class ProcessGone(RuntimeError):
    """The recorded PID no longer names a live process."""


def _linux_start_token(proc: Path) -> str:
    try:
        stat_line = (proc / "stat").read_text(encoding="ascii")
    except FileNotFoundError as exc:
        raise ProcessGone from exc
    except OSError as exc:
        raise OwnershipError from exc
    try:
        closing_parenthesis = stat_line.rfind(")")
        if closing_parenthesis < 0:
            raise ValueError
        fields_after_command = stat_line[closing_parenthesis + 2 :].split()
        if len(fields_after_command) < 20:
            raise ValueError
        start_token = fields_after_command[19]
        if not start_token.isdigit():
            raise ValueError
    except ValueError as exc:
        raise OwnershipError from exc
    return start_token


def _linux_identity(pid: int) -> tuple[str, str, tuple[str, ...], str]:
    proc = Path("/proc") / str(pid)
    start_token = _linux_start_token(proc)
    try:
        executable = str((proc / "exe").resolve(strict=True))
        command = tuple(
            item.decode("utf-8", "surrogateescape")
            for item in (proc / "cmdline").read_bytes().split(b"\0")
            if item
        )
        cwd = str((proc / "cwd").resolve(strict=True))
    except OSError as exc:
        raise OwnershipError from exc
    if not command or _linux_start_token(proc) != start_token:
        raise OwnershipError
    return start_token, executable, command, cwd


def _portable_identity(pid: int) -> tuple[str, str, tuple[str, ...], str]:
    try:
        completed = subprocess.run(
            ["ps", "-p", str(pid), "-o", "lstart=", "-o", "command="],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise ProcessGone from exc
    line = completed.stdout.strip()
    if not line:
        raise ProcessGone
    # POSIX ps prints a fixed five-field start timestamp before the command.
    fields = line.split(maxsplit=5)
    if len(fields) != 6:
        raise OwnershipError
    start_token = " ".join(fields[:5])
    command = tuple(fields[5].split())
    if not command:
        raise OwnershipError
    return start_token, command[0], command, ""


def _identity(pid: int) -> tuple[str, str, tuple[str, ...], str]:
    if sys.platform.startswith("linux"):
        return _linux_identity(pid)
    return _portable_identity(pid)


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _pidfd_reports_exit(pidfd: int | None) -> bool:
    if pidfd is None:
        return False
    readable, _, _ = select.select([pidfd], [], [], 0)
    return bool(readable)


def _identity_or_gone(
    pid: int, pidfd: int | None
) -> tuple[str, str, tuple[str, ...], str]:
    if _pidfd_reports_exit(pidfd):
        raise ProcessGone
    try:
        return _identity(pid)
    except OwnershipError as exc:
        if _pidfd_reports_exit(pidfd):
            raise ProcessGone from exc
        raise


def _read_record(path: Path) -> dict[str, object]:
    try:
        raw = path.read_bytes()
        if not raw or len(raw) > 4096:
            raise ValueError
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise OwnershipError from exc
    if not isinstance(value, dict) or set(value) != _RECORD_KEYS:
        raise OwnershipError
    if value["version"] != _RECORD_VERSION:
        raise OwnershipError
    if not isinstance(value["pid"], int) or isinstance(value["pid"], bool):
        raise OwnershipError
    if int(value["pid"]) <= 0 or any(
        not isinstance(value[key], str) or not value[key]
        for key in ("start_token", "executable", "script", "cwd")
    ):
        raise OwnershipError
    return value


def _sample_agent(
    pid: int, script: Path, checkout: Path, pidfd: int | None
) -> dict[str, object]:
    deadline = time.monotonic() + 2.0
    previous: tuple[str, str, tuple[str, ...], str] | None = None
    while True:
        try:
            start_token, executable, command, cwd = _identity_or_gone(pid, pidfd)
        except OwnershipError:
            if time.monotonic() >= deadline:
                raise
        else:
            current = (start_token, executable, command, cwd)
            cwd_matches = cwd == str(checkout) or (
                not sys.platform.startswith("linux") and not cwd
            )
            if str(script) in command[1:] and cwd_matches and current == previous:
                return {
                    "version": _RECORD_VERSION,
                    "pid": pid,
                    "start_token": start_token,
                    "executable": executable,
                    "script": str(script),
                    "cwd": str(checkout),
                }
            previous = current
            if time.monotonic() >= deadline:
                raise OwnershipError
        time.sleep(0.01)


def _atomic_write(path: Path, value: dict[str, object]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, separators=(",", ":"), sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def write_agent_record(path: Path, pid: int, script: Path, checkout: Path) -> None:
    pidfd = _open_pidfd(pid)
    try:
        record = _sample_agent(
            pid,
            script.resolve(strict=True),
            checkout.resolve(strict=True),
            pidfd,
        )
    finally:
        if pidfd is not None:
            os.close(pidfd)
    _atomic_write(path, record)


def _open_pidfd(pid: int) -> int | None:
    if not hasattr(os, "pidfd_open"):
        return None
    try:
        return os.pidfd_open(pid)
    except ProcessLookupError as exc:
        raise ProcessGone from exc


def _matching_agent_pid(
    path: Path, script: Path, checkout: Path
) -> tuple[int, int | None]:
    record = _read_record(path)
    pid = int(record["pid"])
    if not _pid_is_alive(pid):
        raise ProcessGone
    pidfd = _open_pidfd(pid)
    expected_script = str(script.resolve(strict=True))
    expected_checkout = str(checkout.resolve(strict=True))
    try:
        if record["script"] != expected_script or record["cwd"] != expected_checkout:
            raise OwnershipError
        start_token, executable, command, cwd = _identity_or_gone(pid, pidfd)
        if (
            start_token != record["start_token"]
            or executable != record["executable"]
            or (sys.platform.startswith("linux") and cwd != expected_checkout)
            or expected_script not in command[1:]
        ):
            raise OwnershipError
    except BaseException:
        if pidfd is not None:
            os.close(pidfd)
        raise
    return pid, pidfd


def _wait_for_exit(pid: int, pidfd: int | None, timeout_seconds: float) -> bool:
    if pidfd is not None:
        readable, _, _ = select.select([pidfd], [], [], timeout_seconds)
        return bool(readable)
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if not _pid_is_alive(pid):
            return True
        time.sleep(0.1)
    return not _pid_is_alive(pid)


def _signal_and_wait(pid: int, pidfd: int | None, timeout_seconds: float) -> bool:
    try:
        if pidfd is not None and hasattr(signal, "pidfd_send_signal"):
            signal.pidfd_send_signal(pidfd, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
        return _wait_for_exit(pid, pidfd, timeout_seconds)
    except ProcessLookupError:
        return True
    finally:
        if pidfd is not None:
            os.close(pidfd)


def stop_agent(
    path: Path, script: Path, checkout: Path, timeout_seconds: float
) -> bool:
    pid, pidfd = _matching_agent_pid(path, script, checkout)
    return _signal_and_wait(pid, pidfd, timeout_seconds)


def _read_legacy_pid(path: Path) -> int:
    try:
        text = path.read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError) as exc:
        raise OwnershipError from exc
    if not text.endswith("\n") and not text.isdigit():
        raise OwnershipError
    text = text.strip()
    if not text.isdigit() or text.startswith("0"):
        raise OwnershipError
    return int(text)


def _owns_legacy_worker(pid: int, backend: Path, pidfd: int | None) -> bool:
    _start_token, _executable, command, cwd = _identity_or_gone(pid, pidfd)
    if cwd != str(backend.resolve(strict=True)):
        return False
    canonical_celery = (
        Path(command[0]).name == "celery"
        or (
            len(command) > 1
            and Path(command[0]).name.startswith("python")
            and Path(command[1]).name == "celery"
        )
        or (
            len(command) > 2
            and Path(command[0]).name == "uv"
            and command[1] == "run"
            and command[2] == "celery"
        )
    )
    if not canonical_celery or "worker" not in command:
        return False
    return any(
        command[index] == "-A" and command[index + 1] == "app.celery_app"
        for index in range(len(command) - 1)
    ) and any(
        value in {"--queues=math_reader.ocr", "-Q=math_reader.ocr"}
        or (
            value in {"--queues", "-Q"}
            and index + 1 < len(command)
            and command[index + 1] == "math_reader.ocr"
        )
        for index, value in enumerate(command)
    )


def stop_legacy(path: Path, backend: Path, timeout_seconds: float) -> bool:
    pid = _read_legacy_pid(path)
    if not _pid_is_alive(pid):
        raise ProcessGone
    pidfd = _open_pidfd(pid)
    try:
        if not _owns_legacy_worker(pid, backend, pidfd):
            raise OwnershipError
    except BaseException:
        if pidfd is not None:
            os.close(pidfd)
        raise
    return _signal_and_wait(pid, pidfd, timeout_seconds)


def stop_launched_agent(
    pid: int, script: Path, checkout: Path, timeout_seconds: float
) -> bool:
    pidfd = _open_pidfd(pid)
    try:
        record = _sample_agent(
            pid,
            script.resolve(strict=True),
            checkout.resolve(strict=True),
            pidfd,
        )
        if int(record["pid"]) != pid:
            raise OwnershipError
    except BaseException:
        if pidfd is not None:
            os.close(pidfd)
        raise
    return _signal_and_wait(pid, pidfd, timeout_seconds)


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "action",
        choices=(
            "write-agent",
            "stop-agent",
            "stop-launched-agent",
            "stop-legacy",
            "show-agent-pid",
        ),
    )
    parser.add_argument("record", type=Path)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--script", type=Path)
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--backend", type=Path)
    parser.add_argument("--timeout", type=float, default=5.0)
    arguments = parser.parse_args()
    try:
        if arguments.action == "write-agent":
            if (
                arguments.pid is None
                or arguments.script is None
                or arguments.checkout is None
            ):
                raise OwnershipError
            write_agent_record(
                arguments.record, arguments.pid, arguments.script, arguments.checkout
            )
        elif arguments.action == "stop-agent":
            if arguments.script is None or arguments.checkout is None:
                raise OwnershipError
            if not stop_agent(
                arguments.record,
                arguments.script,
                arguments.checkout,
                arguments.timeout,
            ):
                return 5
        elif arguments.action == "stop-launched-agent":
            if (
                arguments.pid is None
                or arguments.script is None
                or arguments.checkout is None
            ):
                raise OwnershipError
            if not stop_launched_agent(
                arguments.pid,
                arguments.script,
                arguments.checkout,
                arguments.timeout,
            ):
                return 5
        elif arguments.action == "stop-legacy":
            if arguments.backend is None:
                raise OwnershipError
            if not stop_legacy(arguments.record, arguments.backend, arguments.timeout):
                return 5
        else:
            record = _read_record(arguments.record)
            print(record["pid"])
    except ProcessGone:
        return 3
    except (OwnershipError, OSError, ValueError):
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
