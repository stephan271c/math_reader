from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from doc_processing.research_pipeline.s06_analysis.evaluate_reconciliation_corpus import (
    EVALUATION_POLICY_VERSION,
    _assert_output_outside_inputs,
    evaluate_corpus,
    reviewed_recovery_gate,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _corpus(tmp_path: Path) -> tuple[Path, Path, Path, tuple[bytes, bytes, bytes]]:
    paper_id = "2012.40012"
    data_root = tmp_path / "data"
    processed_data_root = tmp_path / "processed_data"
    processed_output_root = tmp_path / "processed_output"
    statement = "Every compact metric space has a finite epsilon net."
    markdown = f"# Theorem 2.3\n\n{statement}\n"
    tex_path = data_root / "101-200" / paper_id / "statements.json"
    markdown_path = (
        processed_data_root
        / "101-200"
        / paper_id
        / paper_id
        / paper_id
        / f"{paper_id}.md"
    )
    llm_path = (
        processed_output_root
        / "101-200"
        / paper_id
        / paper_id
        / paper_id
        / "llm_output"
        / "GLM-5"
        / "resolved_statements.json"
    )
    _write_json(
        tex_path,
        {
            "paper_id": paper_id,
            "source_files_rel": [f"{paper_id}.tex"],
            "aux_compile": {
                "available": True,
                "engine": "pdflatex",
                "attempts": 1,
                "had_errors": False,
            },
            "statements": [
                {
                    "type": "theorem",
                    "statement": statement,
                    "display_number": "2.3",
                    "source_file_rel": f"{paper_id}.tex",
                    "line_number": 10,
                    "references": [],
                }
            ],
        },
    )
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(markdown, encoding="utf-8")
    _write_json(llm_path, {"statements": []})
    return (
        data_root,
        processed_data_root,
        processed_output_root,
        (tex_path.read_bytes(), markdown_path.read_bytes(), llm_path.read_bytes()),
    )


def test_evaluation_is_versioned_diagnostics_only_and_non_mutating(
    tmp_path: Path,
) -> None:
    data_root, processed_data_root, processed_output_root, before = _corpus(tmp_path)

    report, review = evaluate_corpus(
        data_root=data_root,
        processed_data_root=processed_data_root,
        processed_output_root=processed_output_root,
        paper_ids=("2012.40012",),
    )

    paper = report["papers"][0]
    assert report["policy_version"] == EVALUATION_POLICY_VERSION
    assert report["automatic_recovery_enabled"] is False
    assert paper["classifications"]["recovered"] == 1
    assert paper["accepted_recovered_count"] == 0
    assert paper["ocr_span_valid_count"] == 1
    assert review["rows"][0]["categories"] == ["recovery"]
    paths = (
        next(data_root.rglob("statements.json")),
        next(processed_data_root.rglob("*.md")),
        next(processed_output_root.rglob("resolved_statements.json")),
    )
    assert tuple(path.read_bytes() for path in paths) == before


def test_review_gate_requires_all_labels_precision_and_clean_spans(
    tmp_path: Path,
) -> None:
    data_root, processed_data_root, processed_output_root, _ = _corpus(tmp_path)
    _, review = evaluate_corpus(
        data_root=data_root,
        processed_data_root=processed_data_root,
        processed_output_root=processed_output_root,
    )
    assert reviewed_recovery_gate(review)["passed"] is False

    labeled = copy.deepcopy(review)
    labeled["rows"].append(
        {
            "classification": "excluded",
            "categories": ["truncated_or_repeated_candidate"],
            "review": {
                "correct": None,
                "template_contamination": None,
                "truncated_or_wrong_span": None,
            },
        }
    )
    labeled["rows"][0]["review"] = {
        "correct": True,
        "template_contamination": False,
        "truncated_or_wrong_span": False,
    }
    assert reviewed_recovery_gate(labeled) == {
        "passed": True,
        "proposed_count": 1,
        "reviewed_count": 1,
        "correct_count": 1,
        "precision": 1.0,
        "template_contamination_count": 0,
        "truncated_or_wrong_span_count": 0,
        "minimum_precision": 0.99,
    }

    labeled["rows"][0]["review"]["template_contamination"] = True
    assert reviewed_recovery_gate(labeled)["passed"] is False


def test_evaluation_outputs_cannot_be_written_into_corpus(tmp_path: Path) -> None:
    corpus = tmp_path / "data"
    corpus.mkdir()
    with pytest.raises(ValueError, match="outside corpus input roots"):
        _assert_output_outside_inputs(corpus / "report.json", (corpus,))
