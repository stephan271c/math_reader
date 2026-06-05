from __future__ import annotations

import json
from typing import Any, cast

from doc_processing.extraction.contracts import FlattenedStatementPayload
from doc_processing.references.resolver import resolve_directory, resolve_references


def _flattened_statement(**overrides: Any) -> FlattenedStatementPayload:
    payload: dict[str, Any] = {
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
    }
    payload.update(overrides)
    return cast(FlattenedStatementPayload, payload)


def test_resolve_references_keeps_structured_refs_and_used_by_without_audit_fields() -> (
    None
):
    statements = [
        _flattened_statement(
            programmatic_references=[{"raw": "Lemma 1"}],
            reference_audit={"programmatic_only_total": 1},
        ),
        _flattened_statement(
            index=1,
            part_statement_index=1,
            type="Theorem",
            author_label="2",
            system_number="2",
            statement="The theorem uses Lemma 1.",
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1",
                }
            ],
            programmatic_references=[{"raw": "Theorem 2"}],
            reference_audit={"exact_match_total": 1},
        ),
    ]

    result = resolve_references(
        statements,
        {("lemma", "1"): [0], ("theorem", "2"): [1]},
        {},
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[1]["references"][0]
    assert resolved_ref["resolved_index"] == 0
    assert result.statements[0]["used_by"] == [
        {
            "statement_index": 1,
            "part_file": "paper_part_001.json",
            "part_statement_index": 1,
            "references": [
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "resolved_type": "Lemma",
                    "resolution_method": "absolute_target_registry",
                    "resolution_confidence": "high",
                }
            ],
        }
    ]
    for statement in result.statements:
        assert "programmatic_references" not in statement
        assert "reference_audit" not in statement


def test_resolve_directory_does_not_emit_programmatic_audit_fields_or_summary_counts(
    tmp_path,
) -> None:
    part_path = tmp_path / "paper_part_001.json"
    part_path.write_text(
        json.dumps(
            {
                "source_file": "paper_part_001.md",
                "model": "glm-5",
                "usage": {},
                "reasoning": [],
                "response": [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": "1",
                        "inferred": False,
                        "statement": "Lemma statement.",
                        "proof": None,
                        "equations": [],
                        "references": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = resolve_directory(tmp_path, link_equation_bboxes=False)

    statement = result["statements"][0]
    assert statement["references"] == []
    assert statement["used_by"] == []
    assert "programmatic_references" not in statement
    assert "reference_audit" not in statement
    assert "programmatic_reference_total" not in result["summary"]
    assert "structured_comparable_reference_total" not in result["summary"]
    assert "programmatic_only_total" not in result["summary"]
