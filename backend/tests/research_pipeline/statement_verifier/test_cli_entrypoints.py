from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from research_pipeline.s06_analysis.statement_verifier.cli import (
    build_parser,
    main,
)
from tests.safety import TEST_SUBPROCESS_TIMEOUT_SECONDS, sanitized_subprocess_env


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def test_parser_defaults_to_modern_without_diagnostics() -> None:
    args = build_parser().parse_args(["--processed-dir", "/tmp/processed"])

    assert args.mode == "modern"
    assert args.diagnostics is False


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
    result = _run_help(["-m", "research_pipeline.s06_analysis.run_verify_gold_set"])

    assert result.returncode == 0, result.stderr
    assert "--processed-dir" in result.stdout
    assert "--mode {modern,historical}" in result.stdout
    assert "Defaults to the modern" in result.stdout
    assert "production baseline" in result.stdout
    assert "--diagnostics" in result.stdout


def test_run_verify_gold_set_script_prefers_current_checkout(tmp_path: Path) -> None:
    conflicting_package = tmp_path / "doc_processing"
    conflicting_package.mkdir()
    (conflicting_package / "__init__.py").write_text(
        "raise RuntimeError('wrong doc_processing package imported')\n"
    )
    env = {"PYTHONPATH": str(tmp_path)}

    result = _run_help(
        ["research_pipeline/s06_analysis/run_verify_gold_set.py"],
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
            "research_pipeline.s06_analysis.run_verify_gold_set",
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
            "research_pipeline.s06_analysis.run_verify_gold_set",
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


@pytest.mark.parametrize(
    ("input_issue", "expected_detail"),
    [
        ("output_directory", "Missing llm_output directory"),
        ("model_directory", "Model directory missing-model not found"),
        ("gold_schema", "invalid_gold_statement_schema"),
    ],
)
def test_cli_reports_input_issue_without_blanket_regeneration_advice(
    tmp_path: Path, monkeypatch, capsys, input_issue: str, expected_detail: str
) -> None:
    paper_id = "9999.00001"
    data_dir = tmp_path / "data"
    paper_dir = data_dir / paper_id
    paper_dir.mkdir(parents=True)
    (paper_dir / "statements.json").write_text(
        '{"statements": {}}' if input_issue == "gold_schema" else '{"statements": []}',
        encoding="utf-8",
    )
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    argv = [
        "statement-verifier",
        "--paper-id",
        paper_id,
        "--data-dir",
        str(data_dir),
        "--processed-dir",
        str(processed_dir),
    ]
    if input_issue == "model_directory":
        (processed_dir / paper_id / "llm_output").mkdir(parents=True)
        argv.extend(["--model", "missing-model"])
    monkeypatch.setattr(sys, "argv", argv)

    assert main() == 1

    output = capsys.readouterr().out
    assert "verifier inputs are missing or invalid" in output
    assert expected_detail in output
    assert str(tmp_path) in output
    assert "Re-run extraction" not in output
