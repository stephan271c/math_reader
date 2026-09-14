"""Portable POSIX watchdog for Git descendants and their inherited workspace lock.

This stdlib-only script runs in an independent session. Its parent-liveness pipe
closes on worker death, so it can stop Git even when Python cannot run cleanup.
"""

from __future__ import annotations

import argparse
import os
import selectors
import signal
import subprocess
import time


def _terminate_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--parent-fd", type=int, required=True)
    parser.add_argument("--lock-fd", type=int, action="append", default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    arguments = parser.parse_args()
    command = arguments.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command or arguments.timeout <= 0:
        parser.error("A command and a positive timeout are required.")

    child_reader, child_writer = os.pipe()
    os.set_blocking(child_reader, False)
    os.set_blocking(child_writer, False)
    signal.signal(signal.SIGCHLD, lambda *_: None)
    signal.set_wakeup_fd(child_writer)
    process = subprocess.Popen(
        command,
        pass_fds=tuple(arguments.lock_fd),
        start_new_session=True,
    )
    deadline = time.monotonic() + arguments.timeout
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(arguments.parent_fd, selectors.EVENT_READ)
            selector.register(child_reader, selectors.EVENT_READ)
            while process.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return 124
                for event, _ in selector.select(remaining):
                    if event.fd == child_reader:
                        # Every blob read exits promptly; no polling latency per
                        # Git invocation is added to corpus enumeration.
                        os.read(child_reader, 4096)
                    elif not os.read(arguments.parent_fd, 1):
                        # The parent never writes: EOF means its attempt died.
                        return 125
        return (
            process.returncode if process.returncode >= 0 else 128 - process.returncode
        )
    finally:
        _terminate_group(process)
        signal.set_wakeup_fd(-1)
        os.close(child_reader)
        os.close(child_writer)


if __name__ == "__main__":
    raise SystemExit(main())
