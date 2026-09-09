from __future__ import annotations

import json
from typing import Any

import pytest

from doc_processing.extraction.parts import ExtractionPartPayloadError
from doc_processing.references.contracts import build_reference_resolver_statements
from doc_processing.references.resolver import resolve_references
from doc_processing.research_pipeline.s05_postprocess.reference_files import (
    load_flattened_statements,
)


def _normalized_part_payload(
    response: Any,
    *,
    include_response: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "source_file": "paper.md",
        "model": "fixture-model",
        "usage": {},
        "finish_reason": None,
        "reasoning": [],
        "raw_response_chars": 0,
    }
    if include_response:
        payload["response"] = response
    return payload


def test_resolver_loading_rejects_invalid_normalized_extraction_artifact(
    tmp_path,
) -> None:
    part_file = tmp_path / "paper_part_001.json"
    part_file.write_text(
        json.dumps(
            _normalized_part_payload(
                [
                    {
                        "type": "Theorem",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": "Theorem 1. Missing inferred.",
                        "proof": None,
                        "equations": [],
                        "references": [],
                    }
                ]
            )
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="inferred"):
        load_flattened_statements([part_file])


def test_resolver_loading_preserves_file_boundary_tolerance(tmp_path) -> None:
    invalid_json = tmp_path / "paper_part_000.json"
    invalid_json.write_text("{", encoding="utf-8")
    non_object = tmp_path / "paper_part_001.json"
    non_object.write_text(json.dumps([]), encoding="utf-8")
    valid_part = tmp_path / "paper_part_004.json"
    valid_part.write_text(
        json.dumps(
            {
                **_normalized_part_payload(
                    [
                        {
                            "type": "Theorem",
                            "author_label": "1",
                            "system_number": "1",
                            "inferred": False,
                            "statement": "Theorem 1. Valid.",
                            "proof": None,
                            "equations": [],
                            "references": [],
                        }
                    ]
                ),
                "source_file": "valid.md",
            }
        ),
        encoding="utf-8",
    )

    statements, processed, skipped, source_files = load_flattened_statements(
        [invalid_json, non_object, valid_part]
    )

    assert len(statements) == 1
    assert statements[0]["statement"] == "Theorem 1. Valid."
    assert processed == 1
    assert skipped == 2
    assert source_files == ["valid.md"]


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            _normalized_part_payload([], include_response=False),
            r"paper_part_001\.json.*keys mismatch",
        ),
        (
            _normalized_part_payload({}),
            r"paper_part_001\.json.*response must be a statement list",
        ),
        (
            _normalized_part_payload(["bad"]),
            r"paper_part_001\.json.*Statement 0 is not an object",
        ),
    ],
)
def test_resolver_loading_rejects_accepted_artifact_schema_failures(
    tmp_path,
    payload: dict[str, Any],
    message: str,
) -> None:
    part_file = tmp_path / "paper_part_001.json"
    part_file.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ExtractionPartPayloadError, match=message):
        load_flattened_statements([part_file])


def test_reference_resolver_statement_projection_uses_shared_allowlist() -> None:
    debug_payload = {"kept": True}
    references: list[dict[str, Any]] = []
    pdf_region = {
        "page_index": 0,
        "bbox_2d": [1, 2, 3, 4],
        "coordinate_space": "pdf_page",
    }
    proof_pdf_region = {
        "page_index": 1,
        "bbox_2d": [5, 6, 7, 8],
        "coordinate_space": "pdf_page",
    }
    line_region = {"page_index": 0, "global_line_index": 3}
    statement: dict[str, Any] = {
        "type": "Theorem",
        "author_label": "1",
        "system_number": "1",
        "inferred": False,
        "statement": "Theorem 1.",
        "proof": None,
        "equations": [],
        "references": references,
        "index": 0,
        "pdf_regions": [pdf_region],
        "line_regions": [line_region],
        "proof_pdf_regions": [proof_pdf_region],
        "proof_line_regions": [line_region],
        "part_file": "paper_part_001.json",
        "part_statement_index": 0,
        "source_chunk": "Theorem 1.",
        "source_offsets": [0, 10],
        "proof_source_offsets": [11, 20],
        "debug_payload": debug_payload,
    }

    resolver_statements = build_reference_resolver_statements([statement])

    assert len(resolver_statements) == 1
    assert resolver_statements[0] is not statement
    assert resolver_statements[0]["references"] is references
    assert resolver_statements[0]["pdf_regions"] == [pdf_region]
    assert resolver_statements[0]["pdf_regions"][0] is not pdf_region
    assert resolver_statements[0]["line_regions"] == [line_region]
    assert resolver_statements[0]["line_regions"][0] is not line_region
    assert resolver_statements[0]["proof_pdf_regions"] == [proof_pdf_region]
    assert resolver_statements[0]["proof_pdf_regions"][0] is not proof_pdf_region
    assert resolver_statements[0]["proof_line_regions"] == [line_region]
    assert "debug_payload" not in resolver_statements[0]
    assert "part_file" not in resolver_statements[0]
    assert "part_statement_index" not in resolver_statements[0]
    assert "source_chunk" not in resolver_statements[0]
    assert "source_offsets" not in resolver_statements[0]
    assert "proof_source_offsets" not in resolver_statements[0]


@pytest.mark.parametrize("field_name", ["pdf_regions", "proof_pdf_regions"])
def test_reference_resolver_statement_projection_rejects_ocr_regions(
    field_name: str,
) -> None:
    statement = {
        "index": 0,
        "statement": "Theorem 1.",
        field_name: [
            {
                "page_index": 0,
                "bbox_2d": [1, 2, 3, 4],
                "coordinate_space": "ocr_1000",
            }
        ],
    }

    with pytest.raises(ValueError, match=field_name):
        build_reference_resolver_statements([statement])


def test_resolver_preserves_validated_resolver_statement_fields(
    tmp_path,
) -> None:
    part_file = tmp_path / "paper_part_001.json"
    part_file.write_text(
        json.dumps(
            _normalized_part_payload(
                [
                    {
                        "type": "Theorem",
                        "author_label": "1",
                        "system_number": "1",
                        "inferred": False,
                        "statement": "Theorem 1. By Lemma 2, the claim follows.",
                        "proof": None,
                        "equations": ["1.1"],
                        "references": [
                            {
                                "raw": "Lemma 2",
                                "kind": "absolute",
                                "citation": None,
                                "target": "2",
                            }
                        ],
                    }
                ]
            )
        ),
        encoding="utf-8",
    )

    statements, *_ = load_flattened_statements([part_file])
    original_statement = statements[0]
    result = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    statement = result.statements[0]
    assert result.stats.as_raw_dict()["references_total"] == 1
    assert statement is not original_statement
    assert "used_by" not in original_statement
    assert statement["type"] == "Theorem"
    assert statement["author_label"] == "1"
    assert statement["system_number"] == "1"
    assert statement["inferred"] is False
    assert statement["statement"].startswith("Theorem 1")
    assert statement["proof"] is None
    assert statement["equations"] == ["1.1"]
    assert statement["index"] == 0
    assert "part_file" not in statement
    assert "part_statement_index" not in statement
    assert "references" in statement
    assert "used_by" in statement
