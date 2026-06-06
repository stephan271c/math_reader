from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]


def _run_help(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args, "--help"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def test_run_verify_gold_set_module_help() -> None:
    result = _run_help(
        ["-m", "doc_processing.research_pipeline.s06_analysis.run_verify_gold_set"]
    )

    assert result.returncode == 0, result.stderr
    assert "--processed-dir" in result.stdout


def test_run_verify_gold_set_script_help() -> None:
    result = _run_help(
        ["doc_processing/research_pipeline/s06_analysis/run_verify_gold_set.py"]
    )

    assert result.returncode == 0, result.stderr
    assert "--processed-dir" in result.stdout
