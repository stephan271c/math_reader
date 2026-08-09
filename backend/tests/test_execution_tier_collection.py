from __future__ import annotations

import subprocess
import sys

import pytest

from tests.safety import TEST_SUBPROCESS_TIMEOUT_SECONDS, sanitized_subprocess_env


pytestmark = pytest.mark.toolchain


_COLLECTION_TARGETS = (
    "tests/app/core/test_settings.py::test_valid_ocr_task_time_limits_are_preserved",
    "tests/doc_processing/tex_source/test_synctex_page_hints.py::"
    "test_extraction_attaches_statement_and_proof_page_hints",
    "tests/app/db/test_observability_cost_migration.py::"
    "test_observability_cost_legacy_upgrade_preserves_exact_and_null_costs",
    "tests/app/db/test_postgres_migrations.py::"
    "test_postgres_empty_database_to_current_head_matches_application_schema",
)

_LANE_CASES = (
    (
        "domain and not postgres and not network and not slow and not toolchain "
        "and not research and not migration",
        _COLLECTION_TARGETS[1],
    ),
    (
        "sqlite and not postgres and not network and not slow and not toolchain "
        "and not research and not migration",
        _COLLECTION_TARGETS[0],
    ),
    (
        "migration and not postgres and not network",
        _COLLECTION_TARGETS[2],
    ),
    ("postgres", _COLLECTION_TARGETS[3]),
)

_POSTGRES_OVERLAP_EXPRESSIONS = (
    "postgres and migration",
    "postgres and sqlite",
    "postgres and domain",
)


def _collect_nodes(
    marker_expression: str,
) -> tuple[subprocess.CompletedProcess[str], tuple[str, ...]]:
    completed = subprocess.run(
        (
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-m",
            marker_expression,
            *_COLLECTION_TARGETS,
        ),
        cwd=".",
        env=sanitized_subprocess_env(),
        capture_output=True,
        check=False,
        text=True,
        timeout=TEST_SUBPROCESS_TIMEOUT_SECONDS,
    )
    selected_nodes = tuple(
        line for line in completed.stdout.splitlines() if line.startswith("tests/")
    )
    return completed, selected_nodes


def _collection_diagnostics(
    marker_expression: str,
    completed: subprocess.CompletedProcess[str],
) -> str:
    return (
        f"marker expression: {marker_expression!r}\n"
        f"return code: {completed.returncode}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


def test_documented_lane_expressions_collect_one_exclusive_execution_tier() -> None:
    for marker_expression, expected_node in _LANE_CASES:
        completed, selected_nodes = _collect_nodes(marker_expression)
        diagnostics = _collection_diagnostics(marker_expression, completed)

        assert completed.returncode == 0, diagnostics
        assert selected_nodes == (expected_node,), diagnostics


def test_postgres_lane_has_no_local_execution_tier_overlap() -> None:
    for marker_expression in _POSTGRES_OVERLAP_EXPRESSIONS:
        completed, selected_nodes = _collect_nodes(marker_expression)
        diagnostics = _collection_diagnostics(marker_expression, completed)

        assert completed.returncode == pytest.ExitCode.NO_TESTS_COLLECTED, diagnostics
        assert selected_nodes == (), diagnostics
