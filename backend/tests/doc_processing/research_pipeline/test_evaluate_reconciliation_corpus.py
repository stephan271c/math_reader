from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from doc_processing.research_pipeline.s06_analysis import (
    evaluate_reconciliation_corpus as evaluation_module,
)
from doc_processing.research_pipeline.s06_analysis.evaluate_reconciliation_corpus import (
    EVALUATION_POLICY_VERSION,
    _assert_output_outside_inputs,
    _llm_spans,
    _llm_statements,
    evaluate_corpus,
    reviewed_recovery_gate,
)
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source import TexExtractionResult


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _historical_llm_row(statement: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "index": 0,
        "type": "theorem",
        "statement": statement,
        "part_file": "part-0.json",
        "part_statement_index": 0,
    }
    row.update(overrides)
    return row


def _corpus(
    tmp_path: Path,
    *,
    aux_compile: dict[str, object] | None = None,
    matched_llm: bool = False,
) -> tuple[Path, Path, Path, tuple[bytes, bytes, bytes]]:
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
            "aux_compile": (
                aux_compile
                if aux_compile is not None
                else {
                    "available": True,
                    "engine": "pdflatex",
                    "attempts": 1,
                    "had_errors": False,
                }
            ),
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
    _write_json(
        llm_path,
        {
            "statements": (
                [
                    {
                        "index": 0,
                        "type": "theorem",
                        "statement": statement,
                        "part_file": "part-0.json",
                        "part_statement_index": 0,
                    }
                ]
                if matched_llm
                else []
            )
        },
    )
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
    assert paper["classifications"]["recovered"] == 0
    assert paper["classifications"]["unmatched"] == 1
    assert paper["accepted_recovered_count"] == 0
    assert paper["ocr_span_valid_count"] == 0
    assert review["rows"] == []
    paths = (
        next(data_root.rglob("statements.json")),
        next(processed_data_root.rglob("*.md")),
        next(processed_output_root.rglob("resolved_statements.json")),
    )
    assert tuple(path.read_bytes() for path in paths) == before


@pytest.mark.parametrize(
    ("aux_compile", "expected_status", "expected_category"),
    [
        (
            {
                "available": True,
                "engine": "lualatex",
                "attempts": 2,
                "had_errors": True,
            },
            "available",
            "aux_available",
        ),
        (
            {
                "available": False,
                "engine": None,
                "attempts": 2,
                "had_errors": True,
            },
            "failed",
            "aux_failed",
        ),
        (
            {
                "available": False,
                "engine": None,
                "attempts": 0,
                "had_errors": False,
            },
            "unavailable",
            "aux_unavailable",
        ),
    ],
)
def test_evaluation_reports_historical_aux_posture_and_baseline_cohort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    aux_compile: dict[str, object],
    expected_status: str,
    expected_category: str,
) -> None:
    data_root, processed_data_root, processed_output_root, _ = _corpus(
        tmp_path,
        aux_compile=aux_compile,
        matched_llm=True,
    )
    canonical_results: list[TexExtractionResult] = []
    real_reconcile = evaluation_module.reconcile_statements

    def inspect_reconciliation(*args: Any, **kwargs: Any) -> Any:
        tex_result = kwargs["tex_result"]
        canonical_results.append(tex_result)
        assert tex_result.aux.status == "unavailable"
        assert tex_result.aux.mappings_available is False
        return real_reconcile(*args, **kwargs)

    monkeypatch.setattr(
        evaluation_module,
        "reconcile_statements",
        inspect_reconciliation,
    )

    report, review = evaluate_corpus(
        data_root=data_root,
        processed_data_root=processed_data_root,
        processed_output_root=processed_output_root,
    )

    assert len(canonical_results) == 1
    assert report["papers"][0]["aux_status"] == expected_status
    baseline = next(
        row for row in review["rows"] if "exact_match_baseline" in row["categories"]
    )
    assert expected_category in baseline["categories"]
    assert {
        "aux_available",
        "aux_failed",
        "aux_unavailable",
    }.intersection(baseline["categories"]) == {expected_category}


def test_review_gate_requires_all_labels_precision_and_clean_spans(
    tmp_path: Path,
) -> None:
    del tmp_path
    review = {
        "rows": [
            {
                "classification": "recovered",
                "categories": ["recovery"],
                "review": {
                    "correct": None,
                    "template_contamination": None,
                    "truncated_or_wrong_span": None,
                },
            }
        ]
    }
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


def test_historical_llm_adapter_applies_supported_legacy_defaults(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "resolved_statements.json"
    statement = "Every compact metric space is complete."
    rows = _llm_statements(
        {"statements": [_historical_llm_row(statement)]},
        artifact=artifact,
        markdown=statement,
    )

    assert rows.statements[0].to_payload() == {
        "type": "Theorem",
        "author_label": None,
        "system_number": None,
        "inferred": False,
        "statement": statement,
        "proof": None,
        "equations": [],
        "references": [],
        "index": 0,
        "part_file": "part-0.json",
        "part_statement_index": 0,
    }
    assert rows.statement_spans == {0: None}


@pytest.mark.parametrize(
    "row",
    [
        "not-an-object",
        {"index": 0, "type": "theorem", "statement": "Missing origin."},
        {
            "index": 0,
            "type": "theorem",
            "statement": "Bad inferred value.",
            "inferred": "false",
            "part_file": "part-0.json",
            "part_statement_index": 0,
        },
    ],
)
def test_historical_llm_adapter_rejects_malformed_rows_explicitly(
    tmp_path: Path, row: object
) -> None:
    artifact = tmp_path / "resolved_statements.json"

    with pytest.raises(ValueError, match="resolved_statements.json"):
        _llm_statements({"statements": [row]}, artifact=artifact, markdown="")


def test_explicit_historical_span_preserves_duplicate_occurrence_through_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, processed_data_root, processed_output_root, _ = _corpus(
        tmp_path, matched_llm=True
    )
    markdown_path = next(processed_data_root.rglob("*.md"))
    resolved_path = next(processed_output_root.rglob("resolved_statements.json"))
    payload = json.loads(resolved_path.read_text(encoding="utf-8"))
    statement = payload["statements"][0]["statement"]
    markdown = f"{statement}\nseparator\n{statement}"
    second_start = markdown.rindex(statement)
    payload["statements"][0]["markdown_start_offset"] = second_start
    payload["statements"][0]["markdown_end_offset"] = second_start + len(statement)
    markdown_path.write_text(markdown, encoding="utf-8")
    _write_json(resolved_path, payload)

    adapted = _llm_statements(payload, artifact=resolved_path, markdown=markdown)
    assert adapted.statement_spans[0] == TextSpan(
        second_start, second_start + len(statement)
    )

    received_spans: list[dict[int, tuple[int, int] | None]] = []
    real_reconcile = evaluation_module.reconcile_statements

    def inspect_reconciliation(*args: Any, **kwargs: Any) -> Any:
        received_spans.append(dict(kwargs["llm_spans"]))
        return real_reconcile(*args, **kwargs)

    monkeypatch.setattr(
        evaluation_module,
        "reconcile_statements",
        inspect_reconciliation,
    )

    report, _ = evaluate_corpus(
        data_root=data_root,
        processed_data_root=processed_data_root,
        processed_output_root=processed_output_root,
    )

    expected = (second_start, second_start + len(statement))
    assert received_spans == [{0: expected}]
    assert report["papers"][0]["ocr_span_valid_count"] == 1


def test_absent_and_null_historical_spans_use_sequential_duplicate_fallback(
    tmp_path: Path,
) -> None:
    statement = "Every compact metric space is complete."
    markdown = f"{statement}\n{statement}"
    adapted = _llm_statements(
        {
            "statements": [
                _historical_llm_row(statement),
                _historical_llm_row(
                    statement,
                    index=1,
                    part_statement_index=1,
                    markdown_start_offset=None,
                    markdown_end_offset=None,
                ),
            ]
        },
        artifact=tmp_path / "resolved_statements.json",
        markdown=markdown,
    )

    second_start = len(statement) + 1
    assert _llm_spans(adapted, markdown) == {
        0: (0, len(statement)),
        1: (second_start, second_start + len(statement)),
    }


@pytest.mark.parametrize(
    "field",
    ["markdown_start_offset", "markdown_end_offset"],
)
def test_historical_llm_adapter_rejects_asymmetric_explicit_span_presence(
    tmp_path: Path,
    field: str,
) -> None:
    statement = "Every compact metric space is complete."
    row = _historical_llm_row(statement, **{field: None})

    with pytest.raises(
        ValueError,
        match=(
            r"resolved_statements\.json.*statement 0.*fields "
            r"'markdown_start_offset' and 'markdown_end_offset'"
        ),
    ):
        _llm_statements(
            {"statements": [row]},
            artifact=tmp_path / "resolved_statements.json",
            markdown=statement,
        )


@pytest.mark.parametrize(
    "offsets",
    [
        (True, 5),
        (0, None),
        (None, 5),
        (5, 1),
        (0, 0),
        (-1, 5),
        (0, 10_000),
        (0, 4),
    ],
)
def test_historical_llm_adapter_rejects_malformed_explicit_spans(
    tmp_path: Path,
    offsets: tuple[object, object],
) -> None:
    statement = "Every compact metric space is complete."
    row = _historical_llm_row(
        statement,
        markdown_start_offset=offsets[0],
        markdown_end_offset=offsets[1],
    )

    with pytest.raises(
        ValueError,
        match=r"resolved_statements\.json.*statement 0.*markdown_(start|end)_offset",
    ):
        _llm_statements(
            {"statements": [row]},
            artifact=tmp_path / "resolved_statements.json",
            markdown=statement,
        )


@pytest.mark.parametrize("kind", [[], {}, 1, True, None])
def test_historical_llm_adapter_rejects_non_string_reference_kinds(
    tmp_path: Path,
    kind: object,
) -> None:
    statement = "Every compact metric space is complete."
    row = _historical_llm_row(
        statement,
        references=[
            {
                "raw": "Lemma 1",
                "kind": kind,
                "citation": None,
                "target": "1",
            }
        ],
    )

    with pytest.raises(
        ValueError,
        match=r"resolved_statements\.json statement 0 reference 0 field 'kind'",
    ):
        _llm_statements(
            {"statements": [row]},
            artifact=tmp_path / "resolved_statements.json",
            markdown=statement,
        )
