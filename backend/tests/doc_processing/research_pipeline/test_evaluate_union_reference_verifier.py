from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from doc_processing.references.resolver import resolve_references
from doc_processing.research_pipeline.s06_analysis import (
    evaluate_union_reference_verifier,
)
from doc_processing.research_pipeline.s06_analysis.evaluate_union_reference_verifier import (
    _build_union_statements,
    _copy_resolved_references_by_index,
    _resolved_data_from_union_statements,
    evaluate_reports,
    write_outputs,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    Candidate,
    ParseIssue,
    ReferenceAnalysisReport,
    ReferenceSummary,
)


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        pytest.param((0, 0, 0), (None, None, None), id="undefined"),
        pytest.param((2, 1, 2), (0.666667, 0.5, 0.571429), id="mixed"),
    ],
)
def test_persisted_union_summary_uses_shared_confusion_policy(
    counts: tuple[int, int, int],
    expected: tuple[float | None, float | None, float | None],
) -> None:
    true_positive, false_positive, false_negative = counts
    rates = evaluate_union_reference_verifier._summary_rates(
        {
            "found_total": true_positive,
            "extra_total": false_positive,
            "missing_total": false_negative,
            "correct_link_total": true_positive,
            "extra_pred_link_total": false_positive,
            "missing_link_total": false_negative,
        }
    )

    assert (
        rates["mention_precision"],
        rates["mention_recall"],
        rates["mention_f1"],
    ) == expected
    assert (
        rates["link_precision"],
        rates["link_recall"],
        rates["link_f1"],
    ) == expected


def test_union_reference_verifier_uses_resolved_programmatic_references() -> None:
    resolved_payload = {
        "statements": [
            {
                "index": 0,
                "part_file": "paper_part_001.json",
                "part_statement_index": 0,
                "type": "Lemma",
                "author_label": "1",
                "system_number": "1",
                "inferred": False,
                "statement": "Lemma statement.",
                "proof": None,
                "equations": [],
                "references": [],
            },
            {
                "index": 1,
                "part_file": "paper_part_001.json",
                "part_statement_index": 1,
                "type": "Theorem",
                "author_label": "2",
                "system_number": "2",
                "inferred": False,
                "statement": "The theorem statement.",
                "proof": "By Lemma 1.",
                "equations": [],
                "references": [],
                "programmatic_references": [
                    {
                        "raw": "Lemma 1",
                        "kind": "absolute",
                        "citation": None,
                        "target": "1",
                        "source_field": "proof",
                    }
                ],
            },
        ]
    }
    candidates = [
        Candidate(
            global_index=7,
            statement_type="Theorem",
            statement_raw="The theorem statement.",
            statement_norm="the theorem statement",
            tokens=frozenset({"the", "theorem", "statement"}),
            norm_len=21,
            part_file="paper_part_001.json",
            part_number=1,
            index_in_part=1,
        )
    ]

    statements, _stats = _build_union_statements(resolved_payload)
    resolution = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )
    _copy_resolved_references_by_index(
        evaluation_statements=statements,
        resolved_statements=resolution.statements,
    )

    resolved_data = _resolved_data_from_union_statements(
        statements=statements,
        candidates=candidates,
        report_path=Path("resolved_statements.json"),
    )

    source_statement = resolved_data.candidate_global_to_statement[7]
    assert source_statement["part_file"] == "paper_part_001.json"
    assert source_statement["part_statement_index"] == 1
    [reference] = source_statement["references"]
    assert reference["raw"] == "Lemma 1"
    assert reference["kind"] == "absolute"
    assert reference["citation"] is None
    assert reference["target"] == "1"
    assert reference["source_field"] == "proof"
    assert reference["resolved_index"] == 0
    assert reference["resolved_type"] == "Lemma"
    assert reference["resolution_method"] == "exact_unique_author_label"
    assert reference["analysis_status"] == "success"
    assert reference["candidate_resolutions"]


def _write_minimal_union_verifier_fixture(
    tmp_path: Path,
    *,
    paper_id: str = "2012.34567",
) -> tuple[Path, Path, Path]:
    data_root = tmp_path / "data"
    processed_root = tmp_path / "processed"
    bucket = "1-100"
    model_dir = (
        processed_root
        / bucket
        / paper_id
        / "analysis"
        / "reference_verifier"
        / "llm_output"
        / "GLM-5"
    )
    model_dir.mkdir(parents=True)

    statements_dir = data_root / bucket / paper_id
    statements_dir.mkdir(parents=True)
    (statements_dir / "statements.json").write_text(
        json.dumps(
            {
                "statements": [
                    {
                        "type": "Lemma",
                        "statement": "Gold statement.",
                        "references": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "verification_report.json").write_text(
        json.dumps({"matches": []}),
        encoding="utf-8",
    )
    (model_dir / "resolved_statements.json").write_text(
        json.dumps(
            {
                "statements": [
                    {
                        "index": 0,
                        "part_file": f"{paper_id}_part_001.json",
                        "part_statement_index": 0,
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": "1",
                        "inferred": False,
                        "statement": "Gold statement.",
                        "proof": None,
                        "equations": [],
                        "references": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (model_dir / f"{paper_id}_part_001.json").write_text(
        json.dumps(
            {
                "response": [
                    {
                        "type": "Lemma",
                        "statement": "Gold statement.",
                        "references": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return data_root, processed_root, model_dir / "verification_report.json"


@pytest.mark.parametrize(
    ("counts", "expected", "expected_csv"),
    [
        pytest.param((0, 0, 0), (None, None, None), ("", "", ""), id="empty"),
        pytest.param(
            (2, 1, 2),
            (0.666667, 0.5, 0.571429),
            ("0.666667", "0.5", "0.571429"),
            id="mixed",
        ),
    ],
)
def test_evaluate_reports_persists_shared_metric_policy_to_json_and_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    counts: tuple[int, int, int],
    expected: tuple[float | None, float | None, float | None],
    expected_csv: tuple[str, str, str],
) -> None:
    data_root, processed_root, report_path = _write_minimal_union_verifier_fixture(
        tmp_path
    )
    true_positive, false_positive, false_negative = counts

    def analyze_references_with_counts(**kwargs):
        return (
            ReferenceAnalysisReport(
                enabled=True,
                status="ok",
                reason=None,
                summary=ReferenceSummary(
                    found_total=true_positive,
                    extra_total=false_positive,
                    missing_total=false_negative,
                    correct_link_total=true_positive,
                    extra_pred_link_total=false_positive,
                    missing_link_total=false_negative,
                ),
            ),
            [],
        )

    monkeypatch.setattr(
        evaluate_union_reference_verifier,
        "analyze_references",
        analyze_references_with_counts,
    )

    summary = evaluate_reports(
        [report_path],
        data_root=data_root,
        processed_root=processed_root,
        model="GLM-5",
        run_id="test-run",
    )
    output_dir = tmp_path / "output"
    write_outputs(summary, output_dir)

    persisted = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    with (output_dir / "summary.csv").open(newline="", encoding="utf-8") as handle:
        [csv_row] = list(csv.DictReader(handle))

    assert (
        persisted["mention_precision"],
        persisted["mention_recall"],
        persisted["mention_f1"],
    ) == expected
    assert (
        persisted["link_precision"],
        persisted["link_recall"],
        persisted["link_f1"],
    ) == expected
    assert (
        csv_row["mention_precision"],
        csv_row["mention_recall"],
        csv_row["mention_f1"],
    ) == expected_csv
    assert (
        csv_row["link_precision"],
        csv_row["link_recall"],
        csv_row["link_f1"],
    ) == expected_csv


def test_evaluate_reports_aggregates_valid_reports_and_skips_malformed_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, processed_root, first_report = _write_minimal_union_verifier_fixture(
        tmp_path,
        paper_id="2012.40041",
    )
    _data_root, _processed_root, second_report = (
        _write_minimal_union_verifier_fixture(
            tmp_path,
            paper_id="2012.40042",
        )
    )
    malformed_paper = "2012.40043"
    malformed_gold_dir = data_root / "1-100" / malformed_paper
    malformed_gold_dir.mkdir(parents=True)
    (malformed_gold_dir / "statements.json").write_text(
        json.dumps({"statements": []}), encoding="utf-8"
    )
    malformed_report = (
        processed_root
        / "1-100"
        / malformed_paper
        / "analysis"
        / "reference_verifier"
        / "llm_output"
        / "GLM-5"
        / "verification_report.json"
    )
    malformed_report.parent.mkdir(parents=True)
    malformed_report.write_text("{", encoding="utf-8")

    structured = {
        "raw": "Theorem 1",
        "kind": "absolute",
        "citation": None,
        "target": "1",
    }
    added = {
        "raw": "Lemma 2",
        "kind": "absolute",
        "citation": None,
        "target": "2",
        "source_field": "proof",
    }
    for report_path, references, programmatic in (
        (
            first_report,
            [structured],
            [{**structured, "source_field": "statement"}, added],
        ),
        (second_report, [], [added]),
    ):
        resolved_path = report_path.parent / "resolved_statements.json"
        payload = json.loads(resolved_path.read_text(encoding="utf-8"))
        payload["statements"][0]["references"] = references
        payload["statements"][0]["programmatic_references"] = programmatic
        resolved_path.write_text(json.dumps(payload), encoding="utf-8")

    reports = iter(
        [
            ReferenceAnalysisReport(
                enabled=True,
                status="ok",
                reason=None,
                summary=ReferenceSummary(
                    statements_total=2,
                    statements_with_gold_refs=1,
                    gold_total=3,
                    found_total=2,
                    missing_total=1,
                    extra_total=1,
                    gold_link_total=2,
                    correct_link_total=1,
                    missing_link_total=1,
                    extra_pred_link_total=1,
                ),
                by_kind={"absolute": {"gold_total": 3, "found_total": 2}},
                by_result_bucket={"matched": {"found_total": 2}},
            ),
            ReferenceAnalysisReport(
                enabled=True,
                status="ok",
                reason=None,
                summary=ReferenceSummary(
                    statements_total=1,
                    statements_with_gold_refs=1,
                    gold_total=2,
                    found_total=1,
                    missing_total=1,
                    extra_total=0,
                    gold_link_total=1,
                    correct_link_total=1,
                    missing_link_total=0,
                    extra_pred_link_total=0,
                ),
                by_kind={"absolute": {"gold_total": 2, "found_total": 1}},
                by_result_bucket={"matched": {"found_total": 1}},
            ),
        ]
    )
    monkeypatch.setattr(
        evaluate_union_reference_verifier,
        "analyze_references",
        lambda **_kwargs: (next(reports), []),
    )

    summary = evaluate_reports(
        [first_report, second_report, malformed_report],
        data_root=data_root,
        processed_root=processed_root,
        model="GLM-5",
        run_id="multi-report",
    )
    output_dir = tmp_path / "aggregate-output"
    write_outputs(summary, output_dir)
    persisted = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    with (output_dir / "summary.csv").open(newline="", encoding="utf-8") as handle:
        [csv_row] = list(csv.DictReader(handle))

    assert summary["reports_discovered"] == 3
    assert summary["reports_included"] == 2
    assert summary["skipped_reasons"] == {"malformed_report_json": 1}
    assert summary["totals"]["gold_total"] == 5
    assert summary["totals"]["found_total"] == 3
    assert summary["totals"]["missing_total"] == 2
    assert summary["by_kind"]["absolute"]["gold_total"] == 5
    assert summary["by_result_bucket"]["matched"]["found_total"] == 3
    assert summary["union_reference_counts"] == {
        "structured_refs_total": 1,
        "programmatic_refs_total": 3,
        "programmatic_refs_added_total": 2,
    }
    assert summary["included_reports"] == [str(first_report), str(second_report)]
    assert persisted == summary
    assert int(csv_row["gold_total"]) == summary["totals"]["gold_total"]
    assert int(csv_row["structured_refs_total"]) == 1
    assert float(csv_row["mention_recall"]) == summary["mention_recall"]


def test_evaluate_reports_propagates_unexpected_analysis_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, processed_root, report_path = _write_minimal_union_verifier_fixture(
        tmp_path
    )

    def fail_analyze_references(**kwargs):
        raise TypeError("bad invariant")

    monkeypatch.setattr(
        evaluate_union_reference_verifier,
        "analyze_references",
        fail_analyze_references,
    )

    with pytest.raises(
        RuntimeError, match=r"Failed to evaluate union reference report"
    ):
        evaluate_reports(
            [report_path],
            data_root=data_root,
            processed_root=processed_root,
            model="GLM-5",
            run_id="test-run",
        )


def test_evaluate_reports_can_explicitly_skip_unexpected_analysis_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, processed_root, report_path = _write_minimal_union_verifier_fixture(
        tmp_path
    )

    def fail_analyze_references(**kwargs):
        raise TypeError("bad invariant")

    monkeypatch.setattr(
        evaluate_union_reference_verifier,
        "analyze_references",
        fail_analyze_references,
    )

    summary = evaluate_reports(
        [report_path],
        data_root=data_root,
        processed_root=processed_root,
        model="GLM-5",
        run_id="test-run",
        skip_unexpected_errors=True,
    )

    assert summary["reports_included"] == 0
    assert summary["skipped_reasons"] == {"error:TypeError": 1}


def test_evaluate_reports_skips_malformed_report_json_with_narrow_reason(
    tmp_path: Path,
) -> None:
    data_root, processed_root, report_path = _write_minimal_union_verifier_fixture(
        tmp_path
    )
    report_path.write_text("{", encoding="utf-8")

    summary = evaluate_reports(
        [report_path],
        data_root=data_root,
        processed_root=processed_root,
        model="GLM-5",
        run_id="test-run",
    )

    assert summary["reports_included"] == 0
    assert summary["skipped_reasons"] == {"malformed_report_json": 1}


def test_evaluate_reports_skips_malformed_resolved_json_with_narrow_reason(
    tmp_path: Path,
) -> None:
    data_root, processed_root, report_path = _write_minimal_union_verifier_fixture(
        tmp_path
    )
    (report_path.parent / "resolved_statements.json").write_text("{", encoding="utf-8")

    summary = evaluate_reports(
        [report_path],
        data_root=data_root,
        processed_root=processed_root,
        model="GLM-5",
        run_id="test-run",
    )

    assert summary["reports_included"] == 0
    assert summary["skipped_reasons"] == {"malformed_resolved_json": 1}


def test_evaluate_reports_skips_malformed_gold_json_with_narrow_reason(
    tmp_path: Path,
) -> None:
    data_root, processed_root, report_path = _write_minimal_union_verifier_fixture(
        tmp_path
    )
    bucket = "1-100"
    paper_id = "2012.34567"
    (data_root / bucket / paper_id / "statements.json").write_text(
        "{",
        encoding="utf-8",
    )

    summary = evaluate_reports(
        [report_path],
        data_root=data_root,
        processed_root=processed_root,
        model="GLM-5",
        run_id="test-run",
    )

    assert summary["reports_included"] == 0
    assert summary["skipped_reasons"] == {"malformed_gold_statements_json": 1}


def test_evaluate_reports_skips_invalid_gold_schema_with_narrow_reason(
    tmp_path: Path,
) -> None:
    data_root, processed_root, report_path = _write_minimal_union_verifier_fixture(
        tmp_path
    )
    bucket = "1-100"
    paper_id = "2012.34567"
    (data_root / bucket / paper_id / "statements.json").write_text(
        json.dumps({"statements": [{"type": "Lemma", "references": []}]}),
        encoding="utf-8",
    )

    summary = evaluate_reports(
        [report_path],
        data_root=data_root,
        processed_root=processed_root,
        model="GLM-5",
        run_id="test-run",
    )

    assert summary["reports_included"] == 0
    assert summary["skipped_reasons"] == {"invalid_gold_statement_schema": 1}


def test_evaluate_reports_skips_candidate_parse_errors_with_narrow_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, processed_root, report_path = _write_minimal_union_verifier_fixture(
        tmp_path
    )

    def load_candidates_with_parse_error(llm_output_dirs):
        return (
            [],
            [ParseIssue(file=str(report_path.parent / "bad_part.json"), error="bad")],
            1,
            [],
        )

    monkeypatch.setattr(
        evaluate_union_reference_verifier,
        "load_candidates",
        load_candidates_with_parse_error,
    )

    summary = evaluate_reports(
        [report_path],
        data_root=data_root,
        processed_root=processed_root,
        model="GLM-5",
        run_id="test-run",
    )

    assert summary["reports_included"] == 0
    assert summary["skipped_reasons"] == {"candidate_parse_errors": 1}


def test_evaluate_reports_skips_missing_reference_summary_with_narrow_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, processed_root, report_path = _write_minimal_union_verifier_fixture(
        tmp_path
    )

    def analyze_references_without_summary(**kwargs):
        return (
            ReferenceAnalysisReport(
                enabled=True,
                status="unavailable",
                reason="missing_summary",
                summary=None,
            ),
            [],
        )

    monkeypatch.setattr(
        evaluate_union_reference_verifier,
        "analyze_references",
        analyze_references_without_summary,
    )

    summary = evaluate_reports(
        [report_path],
        data_root=data_root,
        processed_root=processed_root,
        model="GLM-5",
        run_id="test-run",
    )

    assert summary["reports_included"] == 0
    assert summary["skipped_reasons"] == {"reference_report_missing_summary": 1}
