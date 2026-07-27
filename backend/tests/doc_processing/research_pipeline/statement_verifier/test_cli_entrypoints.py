from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from tests.safety import TEST_SUBPROCESS_TIMEOUT_SECONDS, sanitized_subprocess_env


PROJECT_ROOT = Path(__file__).resolve().parents[4]


def _run_help(
    args: list[str], *, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args, "--help"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        env=sanitized_subprocess_env(env),
        text=True,
        timeout=TEST_SUBPROCESS_TIMEOUT_SECONDS,
    )


def test_run_verify_gold_set_module_help() -> None:
    result = _run_help(
        ["-m", "doc_processing.research_pipeline.s06_analysis.run_verify_gold_set"]
    )

    assert result.returncode == 0, result.stderr
    assert "--processed-dir" in result.stdout
    assert "--policy {legacy-2026,evidence-v2}" in result.stdout
    assert "Defaults to frozen legacy-2026" in result.stdout


def test_run_verify_gold_set_script_prefers_current_checkout(tmp_path: Path) -> None:
    conflicting_package = tmp_path / "doc_processing"
    conflicting_package.mkdir()
    (conflicting_package / "__init__.py").write_text(
        "raise RuntimeError('wrong doc_processing package imported')\n"
    )
    env = {"PYTHONPATH": str(tmp_path)}

    result = _run_help(
        ["doc_processing/research_pipeline/s06_analysis/run_verify_gold_set.py"],
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert "--processed-dir" in result.stdout


def test_cli_requires_processed_dir(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "doc_processing.research_pipeline.s06_analysis.run_verify_gold_set",
            "--all",
            "--data-dir",
            str(data_dir),
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        env=sanitized_subprocess_env(),
        text=True,
        timeout=TEST_SUBPROCESS_TIMEOUT_SECONDS,
    )

    assert result.returncode != 0
    assert "--processed-dir" in result.stderr


def test_cli_missing_paper_id_statements_returns_error(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    processed_dir = tmp_path / "processed_output"
    data_dir.mkdir()
    processed_dir.mkdir()

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "doc_processing.research_pipeline.s06_analysis.run_verify_gold_set",
            "--paper-id",
            "9999.40404",
            "--data-dir",
            str(data_dir),
            "--processed-dir",
            str(processed_dir),
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        env=sanitized_subprocess_env(),
        text=True,
        timeout=TEST_SUBPROCESS_TIMEOUT_SECONDS,
    )

    assert result.returncode == 1
    assert "Error: statements.json not found for paper 9999.40404" in result.stdout
