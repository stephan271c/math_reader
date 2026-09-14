from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess
import shlex
import sys
from threading import Event

import pytest

from app.external_sources.workspace import (
    external_source_workspace_lock,
    run_workspace_call,
)


async def test_process_workspace_lock_survives_contender_and_releases_on_owner_death(
    tmp_path: Path,
) -> None:
    path = tmp_path / ".source.lock"
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import fcntl, pathlib, sys; "
            "stream = pathlib.Path(sys.argv[1]).open('a+b'); "
            "fcntl.flock(stream, fcntl.LOCK_EX); "
            "print('locked', flush=True); sys.stdin.read()",
            str(path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    entered = asyncio.Event()

    async def replacement() -> None:
        async with external_source_workspace_lock(path):
            entered.set()

    task = None
    try:
        assert process.stdout is not None
        assert (
            await asyncio.wait_for(asyncio.to_thread(process.stdout.readline), 5)
            == "locked\n"
        )
        task = asyncio.create_task(replacement())
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(entered.wait(), 0.2)
        assert not task.done()
        process.kill()
        await asyncio.to_thread(process.wait, 5)
        await asyncio.wait_for(task, 2)
        assert entered.is_set()
        assert path.exists()
    finally:
        if process.poll() is None:
            process.kill()
            await asyncio.to_thread(process.wait, 5)
        if task is not None and not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        if process.stdin is not None:
            process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()


async def test_cancellation_retains_workspace_fence_until_mutation_thread_exits(
    tmp_path: Path,
) -> None:
    path = tmp_path / ".source.lock"
    started, release = Event(), Event()
    replacement_entered = asyncio.Event()

    def mutation() -> None:
        started.set()
        if not release.wait(5):
            raise RuntimeError("test mutation was not released")
        (tmp_path / "snapshot").write_text("settled", encoding="utf-8")

    async def old_attempt() -> None:
        async with external_source_workspace_lock(path):
            await run_workspace_call(mutation)

    async def replacement() -> None:
        async with external_source_workspace_lock(path):
            assert (tmp_path / "snapshot").read_text(encoding="utf-8") == "settled"
            replacement_entered.set()

    old = asyncio.create_task(old_attempt())
    new = None
    try:
        assert await asyncio.to_thread(started.wait, 2)
        old.cancel()
        new = asyncio.create_task(replacement())
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(replacement_entered.wait(), 0.2)
        assert not old.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(old, 2)
        if new is not None:
            await asyncio.wait_for(new, 2)


async def test_killed_worker_keeps_git_descendants_fenced_until_watchdog_exit(
    tmp_path: Path,
) -> None:
    lock_path = tmp_path / ".source.lock"
    started = tmp_path / "git-started"
    output = tmp_path / "snapshot"
    helper = tmp_path / "git-helper.py"
    helper.write_text(
        "from pathlib import Path\nimport time\n"
        f"Path({str(started)!r}).touch()\n"
        "time.sleep(1)\n"
        f"Path({str(output)!r}).write_text('obsolete')\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    program = (
        "import asyncio, sys\nfrom pathlib import Path\n"
        "from app.external_sources.sync import _run_git_command\n"
        "from app.external_sources.workspace import external_source_workspace_lock, run_workspace_call\n"
        "async def run():\n"
        "    async with external_source_workspace_lock(Path(sys.argv[1])):\n"
        "        await run_workspace_call(_run_git_command, "
        "('git', '-c', sys.argv[2], 'fixture'), cwd=None, timeout=2)\n"
        "asyncio.run(run())\n"
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            program,
            str(lock_path),
            "alias.fixture=!exec " + shlex.join([sys.executable, str(helper)]),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(8):
            while not started.exists():
                assert process.poll() is None
                await asyncio.sleep(0.02)
        process.kill()
        await asyncio.to_thread(process.wait, 2)

        async def replacement() -> None:
            async with external_source_workspace_lock(lock_path):
                assert not output.exists()
                output.write_text("replacement", encoding="utf-8")

        await asyncio.wait_for(replacement(), 8)
        await asyncio.sleep(0.1)
        assert output.read_text(encoding="utf-8") == "replacement"
    finally:
        if process.poll() is None:
            process.kill()
            await asyncio.to_thread(process.wait, 2)
