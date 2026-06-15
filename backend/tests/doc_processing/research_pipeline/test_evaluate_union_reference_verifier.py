from __future__ import annotations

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
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    Candidate,
    ParseIssue,
    ReferenceAnalysisReport,
)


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

    source_statement = resolved_data["candidate_global_to_statement"][7]
    assert source_statement["part_file"] == "paper_part_001.json"
    assert source_statement["part_statement_index"] == 1
    assert source_statement["references"] == [
        {
            "raw": "Lemma 1",
            "kind": "absolute",
            "citation": None,
            "target": "1",
            "source_field": "proof",
            "resolved_index": 0,
            "resolved_type": "Lemma",
            "resolution_method": "absolute_target_registry",
            "resolution_confidence": "high",
            "analysis_status": "success",
        }
    ]


def _write_minimal_union_verifier_fixture(
    tmp_path: Path,
) -> tuple[Path, Path, Path]:
    data_root = tmp_path / "data"
    processed_root = tmp_path / "processed"
    bucket = "1-100"
    paper_id = "1234.56789"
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
    paper_id = "1234.56789"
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
    paper_id = "1234.56789"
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
