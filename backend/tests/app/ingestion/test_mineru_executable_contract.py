from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import textwrap

import pytest

from app.core.config import Settings
from app.ingestion.ocr_providers.mineru_runtime import (
    AvailableMineruRuntime,
    MineruExecutableResolver,
    MineruExecutionContext,
    MineruRawRunner,
    MineruRuntimeTimeoutError,
)
from app.settings.ocr import MineruOcrPreference


pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX process contract")


def _install_fake_mineru(tmp_path: Path, *, behavior: str = "success") -> Path:
    """Install an executable fake that implements MinerU's observable CLI contract."""

    executable = tmp_path / f"mineru-{behavior}"
    executable.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import argparse
            import json
            from pathlib import Path
            import subprocess
            import sys
            import time

            if sys.argv[1:] == ["--version"]:
                print("mineru 3.4.2")
                raise SystemExit(0)

            parser = argparse.ArgumentParser()
            parser.add_argument("-p", required=True)
            parser.add_argument("-o", required=True)
            parser.add_argument("-m", required=True)
            parser.add_argument("-b", required=True)
            parser.add_argument("--effort", required=True)
            args = parser.parse_args()
            Path(__file__).with_suffix(".invocation.json").write_text(
                json.dumps({{
                    "pdf": Path(args.p).read_bytes().decode("ascii"),
                    "method": args.m,
                    "backend": args.b,
                    "effort": args.effort,
                }}),
                encoding="utf-8",
            )

            if {behavior!r} == "hang":
                child = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(60)"]
                )
                Path(__file__).with_suffix(".pids").write_text(
                    f"{{os.getpid() if False else __import__('os').getpid()}} {{child.pid}}",
                    encoding="utf-8",
                )
                time.sleep(60)

            artifact_root = Path(args.o) / Path(args.p).stem / "hybrid_auto"
            artifact_root.mkdir(parents=True)
            (artifact_root / "source.md").write_text(
                "# Executable fake\\n\\nCanonical output.", encoding="utf-8"
            )
            (artifact_root / "source_content_list_v2.json").write_text(
                json.dumps([[{{
                    "type": "text",
                    "text": "Canonical output.",
                    "page_idx": 0,
                    "bbox": [10, 20, 300, 60],
                }}]]),
                encoding="utf-8",
            )
            """
        ),
        encoding="utf-8",
    )
    executable.chmod(0o755)
    return executable


def _runner(executable: Path, *, timeout_seconds: int = 10) -> MineruRawRunner:
    return MineruRawRunner(
        MineruExecutionContext(
            runtime=AvailableMineruRuntime(
                executable=str(executable),
                version="3.4.2",
                discovery_source="configured",
            )
        ),
        settings=Settings(
            _env_file=None,
            ocr_task_soft_time_limit_seconds=timeout_seconds,
            ocr_task_time_limit_seconds=timeout_seconds + 2,
        ),
    )


async def _wait_for_path(path: Path) -> None:
    for _ in range(200):
        if path.exists():
            return
        await asyncio.sleep(0.01)
    pytest.fail(f"Timed out waiting for fake MinerU marker: {path}")


async def _assert_process_not_running(pid: int) -> None:
    for _ in range(200):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().split()[2]
        except (FileNotFoundError, ProcessLookupError):
            return
        if state == "Z":
            return
        await asyncio.sleep(0.01)
    pytest.fail(f"MinerU process {pid} remained live after runner settlement")


@pytest.mark.asyncio
async def test_executable_fake_contract_probes_invokes_and_reads_output_tree(
    tmp_path: Path,
) -> None:
    executable = _install_fake_mineru(tmp_path)
    readiness = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_executable=str(executable))
    )

    assert isinstance(readiness, AvailableMineruRuntime)
    assert readiness.version == "3.4.2"
    output = await _runner(executable).run_pdf(b"%PDF executable contract")

    invocation = json.loads(
        executable.with_suffix(".invocation.json").read_text(encoding="utf-8")
    )
    assert invocation == {
        "pdf": "%PDF executable contract",
        "method": "auto",
        "backend": "hybrid-engine",
        "effort": "medium",
    }
    assert output.markdown == "# Executable fake\n\nCanonical output."
    assert output.content_list == [
        [
            {
                "type": "text",
                "text": "Canonical output.",
                "page_idx": 0,
                "bbox": [10, 20, 300, 60],
            }
        ]
    ]


@pytest.mark.asyncio
async def test_timeout_terminates_and_reaps_the_fake_cli_process_group(
    tmp_path: Path,
) -> None:
    executable = _install_fake_mineru(tmp_path, behavior="hang")

    with pytest.raises(MineruRuntimeTimeoutError, match="exceeded 1 seconds"):
        await _runner(executable, timeout_seconds=1).run_pdf(b"%PDF timeout")

    parent_pid, child_pid = map(
        int, executable.with_suffix(".pids").read_text(encoding="utf-8").split()
    )
    await _assert_process_not_running(parent_pid)
    await _assert_process_not_running(child_pid)


@pytest.mark.asyncio
async def test_cancellation_settles_the_fake_cli_process_group_before_reraising(
    tmp_path: Path,
) -> None:
    executable = _install_fake_mineru(tmp_path, behavior="hang")
    task = asyncio.create_task(
        _runner(executable, timeout_seconds=10).run_pdf(b"%PDF cancellation")
    )
    await _wait_for_path(executable.with_suffix(".pids"))

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    parent_pid, child_pid = map(
        int, executable.with_suffix(".pids").read_text(encoding="utf-8").split()
    )
    await _assert_process_not_running(parent_pid)
    await _assert_process_not_running(child_pid)
