from __future__ import annotations

import json
import subprocess
import sys
import tracemalloc

import pytest

from doc_processing.research_pipeline.s06_analysis.benchmark_statement_alignment import (
    run_statement_alignment_benchmark,
)


def _assert_stable_report_facts(report: dict[str, object]) -> None:
    assert report["schema_version"] == "statement-alignment-benchmark-v4"
    assert report["workload"] == {
        "kind": "sparse-large-paper",
        "source_row_count": 8,
        "candidate_row_count": 11,
        "requested_pair_count": 88,
    }
    measurement = report["measurement"]
    result = report["result"]
    assert isinstance(measurement, dict)
    assert isinstance(result, dict)
    assert measurement["scope"] == "matcher_only"
    assert result["largest_work_unit_pair_count"] == 88
    assert result["evaluated_pair_count"] == 0


def test_research_benchmark_reports_structural_workload() -> None:
    _assert_stable_report_facts(run_statement_alignment_benchmark(8, 11))


def test_research_benchmark_runs_by_module_path() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "doc_processing.research_pipeline.s06_analysis."
            "benchmark_statement_alignment",
            "--sources",
            "8",
            "--candidates",
            "11",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    _assert_stable_report_facts(json.loads(completed.stdout))


def test_research_benchmark_rejects_an_existing_process_trace() -> None:
    started_tracing = not tracemalloc.is_tracing()
    if started_tracing:
        tracemalloc.start()
    try:
        with pytest.raises(RuntimeError, match="untraced research process"):
            run_statement_alignment_benchmark(8, 11)
        assert tracemalloc.is_tracing() is True
    finally:
        if started_tracing:
            tracemalloc.stop()
