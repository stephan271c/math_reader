from __future__ import annotations

import json

from doc_processing.research_pipeline.s06_analysis.refactor_benchmark_inventory import (
    add_comparison,
    build_inventory,
)


def _write_json(path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_build_inventory_counts_statement_and_processed_artifacts(tmp_path) -> None:
    data_dir = tmp_path / "data"
    processed_dir = tmp_path / "processed_output"

    _write_json(
        data_dir / "1-100" / "paper-a" / "statements.json",
        {"statements": [{"statement": "A"}, {"statement": "B"}]},
    )
    _write_json(
        data_dir / "1-100" / "paper-b" / "statements.json",
        {"statements": []},
    )
    invalid_path = data_dir / "1-100" / "paper-c" / "statements.json"
    invalid_path.parent.mkdir(parents=True, exist_ok=True)
    invalid_path.write_text("{not json", encoding="utf-8")

    _write_json(
        processed_dir
        / "1-100"
        / "paper-a"
        / "llm_output"
        / "GLM-5"
        / "resolved_statements.json",
        {},
    )
    _write_json(
        processed_dir
        / "1-100"
        / "paper-a"
        / "llm_output"
        / "GLM-5"
        / "verification_report.json",
        {},
    )

    inventory = build_inventory(data_dir, processed_dir)

    assert inventory["counts"] == {
        "statement_file_count": 3,
        "total_statements": 2,
        "zero_statement_file_count": 1,
        "invalid_statement_file_count": 1,
        "resolved_statement_file_count": 1,
        "verification_report_count": 1,
    }
    assert inventory["zero_statement_files"] == ["1-100/paper-b/statements.json"]
    assert inventory["invalid_statement_files"][0]["path"] == (
        "1-100/paper-c/statements.json"
    )


def test_add_comparison_reports_count_and_zero_file_deltas(tmp_path) -> None:
    data_dir = tmp_path / "data"
    processed_dir = tmp_path / "processed_output"

    _write_json(
        data_dir / "1-100" / "paper-a" / "statements.json",
        {"statements": []},
    )
    current = build_inventory(data_dir, processed_dir)
    previous = {
        "generated_at": "2026-05-19T00:00:00+00:00",
        "counts": {
            "statement_file_count": 1,
            "total_statements": 3,
            "zero_statement_file_count": 0,
            "invalid_statement_file_count": 0,
            "resolved_statement_file_count": 2,
            "verification_report_count": 2,
        },
        "zero_statement_files": [],
    }

    compared = add_comparison(current, previous)

    assert compared["comparison"]["count_deltas"]["total_statements"] == -3
    assert compared["comparison"]["count_deltas"]["zero_statement_file_count"] == 1
    assert compared["comparison"]["new_zero_statement_files"] == [
        "1-100/paper-a/statements.json"
    ]
    assert compared["comparison"]["no_longer_zero_statement_files"] == []
