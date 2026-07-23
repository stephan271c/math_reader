from __future__ import annotations

import json
from typing import Any

import pytest

from doc_processing.references import resolved_graph, resolver as resolver_module
from doc_processing.references.contracts import (
    RESOLVER_STATEMENT_FIELDS,
    ReferenceResolverStatementPayload,
)
from doc_processing.references.resolver import resolve_directory, resolve_references


def _resolver_statement(**overrides: Any) -> ReferenceResolverStatementPayload:
    payload: dict[str, Any] = {
        "index": 0,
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
    return payload


def test_live_resolver_builds_one_canonical_statement_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    original_index = resolved_graph.statement_by_index

    def spy_index(statements: object) -> dict[int, object]:
        nonlocal calls
        calls += 1
        return original_index(statements)  # type: ignore[arg-type,return-value]

    monkeypatch.setattr(resolver_module, "statement_by_index", spy_index)
    monkeypatch.setattr(resolved_graph, "statement_by_index", spy_index)

    result = resolver_module.resolve_reference_graph(
        [_resolver_statement(index=4), _resolver_statement(index=9)],
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    assert calls == 1
    assert [statement["index"] for statement in result.graph.publish()] == [4, 9]


def test_resolve_references_projects_raw_extraction_shape_at_entrypoint() -> None:
    raw_statements: list[dict[str, Any]] = [
        {
            "index": 0,
            "part_file": "paper_part_001.json",
            "part_statement_index": 0,
            "source_chunk": "Lemma 1. Lemma statement.",
            "source_offsets": [0, 24],
            "proof_source_offsets": None,
            "programmatic_references": [],
            "reference_audit": {"status": "debug"},
            "debug_payload": {"ignored": True},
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
            "source_chunk": "Theorem 2. By Lemma 1.",
            "source_offsets": [25, 48],
            "proof_source_offsets": [39, 48],
            "programmatic_references": [
                {"raw": "Lemma 1", "kind": "absolute", "target": "1"}
            ],
            "reference_audit": {"status": "debug"},
            "debug_payload": {"ignored": True},
            "type": "Theorem",
            "author_label": "2",
            "system_number": "2",
            "inferred": False,
            "statement": "Theorem statement.",
            "proof": "By Lemma 1.",
            "equations": [],
            "references": [
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1",
                }
            ],
        },
    ]

    result = resolve_references(
        raw_statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    allowed_output_fields = set(RESOLVER_STATEMENT_FIELDS) | {"used_by"}
    forbidden_fields = {
        "part_file",
        "part_statement_index",
        "source_chunk",
        "source_offsets",
        "proof_source_offsets",
        "programmatic_references",
        "reference_audit",
        "debug_payload",
    }
    assert result.statements[1]["references"][0]["resolved_index"] == 0
    for statement in result.statements:
        assert set(statement) <= allowed_output_fields
        assert forbidden_fields.isdisjoint(statement)
        assert "references" in statement
        assert "used_by" in statement


def test_resolve_references_keeps_structured_refs_and_projects_shared_fields() -> None:
    statements = [
        _resolver_statement(
            markdown_start_offset=12,
            debug_payload={"source": "test"},
        ),
        _resolver_statement(
            index=1,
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
            markdown_start_offset=80,
            debug_payload={"source": "test"},
        ),
    ]

    result = resolve_references(
        statements,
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
    assert result.statements[0]["markdown_start_offset"] == 12
    for statement in result.statements:
        assert "debug_payload" not in statement


def test_resolve_references_uses_non_dense_statement_identity() -> None:
    statements = [
        _resolver_statement(
            index=10,
            author_label="1",
            system_number="1",
            statement="Lemma 1. Non-dense identity.",
            markdown_start_offset=10,
        ),
        _resolver_statement(
            index=20,
            type="Theorem",
            author_label="2",
            system_number="2",
            statement="The theorem uses Lemma 1.",
            markdown_start_offset=100,
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1",
                }
            ],
        ),
    ]

    result = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[1]["references"][0]
    assert resolved_ref["resolved_index"] == 10
    assert resolved_ref["resolved_type"] == "Lemma"
    assert result.statements[0]["used_by"] == [
        {
            "statement_index": 20,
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


def test_resolve_references_preserves_assumption_primary_for_range() -> None:
    statements = [
        _resolver_statement(
            index=10,
            type="Assumption",
            author_label="1",
            system_number="1",
            statement="Assumption 1. First assumption.",
            markdown_start_offset=10,
        ),
        _resolver_statement(
            index=20,
            type="Assumption",
            author_label="2",
            system_number="2",
            statement="Assumption 2. Second assumption.",
            markdown_start_offset=20,
        ),
        _resolver_statement(
            index=30,
            type="Theorem",
            author_label="3",
            system_number="3",
            statement="The theorem uses Assumptions 1-2.",
            markdown_start_offset=30,
            references=[
                {
                    "raw": "Assumptions 1-2",
                    "kind": "absolute",
                    "citation": None,
                    "target": None,
                    "grouped_atomic": True,
                }
            ],
        ),
    ]

    result = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[2]["references"][0]
    assert resolved_ref["resolved_index"] == 10
    assert resolved_ref["resolved_indices"] == [10, 20]
    assert resolved_ref["resolved_type"] == "Assumption"
    assert resolved_ref["resolution_method"] == "absolute_assumption_registry"


def test_resolve_references_preserves_assumption_primary_after_equation_link(
    monkeypatch: Any,
) -> None:
    link_calls: list[str] = []

    def fake_link_equation_reference(
        ref_copy: dict[str, Any],
        **_: Any,
    ) -> list[int]:
        link_calls.append(str(ref_copy.get("raw")))
        ref_copy["equation_link"] = {
            "status": "linked_statement",
            "equation_labels": ["2"],
            "search_mode": "near_then_global",
            "statement_anchor_bboxes": [],
            "equation_bbox_matches": [],
            "linked_statement_indices": [20],
            "linked_bbox_refs": [],
        }
        return [20]

    monkeypatch.setattr(
        "doc_processing.references.absolute._link_equation_reference",
        fake_link_equation_reference,
    )
    statements = [
        _resolver_statement(
            index=10,
            type="Assumption",
            author_label="1",
            system_number="1",
            statement="Assumption 1. First assumption.",
            markdown_start_offset=10,
        ),
        _resolver_statement(
            index=20,
            type="Assumption",
            author_label="2",
            system_number="2",
            statement="Assumption 2. Second assumption.",
            markdown_start_offset=20,
        ),
        _resolver_statement(
            index=30,
            type="Theorem",
            author_label="3",
            system_number="3",
            statement="The theorem uses Assumptions 1-2.",
            markdown_start_offset=30,
            references=[
                {
                    "raw": "Assumptions 1-2",
                    "kind": "absolute",
                    "citation": None,
                    "target": None,
                    "grouped_atomic": True,
                    "equation_reference": True,
                    "equation_labels": ["2"],
                }
            ],
        ),
    ]

    result = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=True,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[2]["references"][0]
    assert link_calls == ["Assumptions 1-2"]
    assert resolved_ref["resolved_index"] == 10
    assert resolved_ref["resolved_indices"] == [10, 20]
    assert resolved_ref["equation_link"]["linked_statement_indices"] == [20]


def test_resolve_references_prefers_closest_markdown_offset_over_index() -> None:
    statements = [
        _resolver_statement(
            index=0, statement="Nearby lemma.", markdown_start_offset=990
        ),
        _resolver_statement(
            index=1,
            statement="Index-near but document-far lemma.",
            markdown_start_offset=10,
        ),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="2",
            statement="The theorem uses Lemma 1.",
            markdown_start_offset=1000,
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1",
                }
            ],
        ),
    ]

    result = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    assert result.statements[2]["references"][0]["resolved_index"] == 0


def test_resolve_references_prefers_closest_markdown_offset_without_ambiguity() -> None:
    statements = [
        _resolver_statement(
            index=0,
            statement="Closest lemma.",
            markdown_start_offset=900,
        ),
        _resolver_statement(
            index=1,
            statement="Nearby but farther lemma.",
            markdown_start_offset=800,
        ),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="2",
            statement="The theorem uses Lemma 1.",
            markdown_start_offset=1000,
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1",
                }
            ],
        ),
    ]

    result = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[2]["references"][0]
    assert resolved_ref["resolved_index"] == 0
    assert resolved_ref["resolution_method"] == "absolute_target_registry"
    assert "candidate_resolutions" not in resolved_ref


def test_ambiguous_candidate_diagnostics_use_neutral_locality_fields() -> None:
    statements = [
        _resolver_statement(
            index=0, statement="First lemma.", markdown_start_offset=100
        ),
        _resolver_statement(
            index=1,
            statement="Second lemma.",
            markdown_start_offset=300,
        ),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="2",
            statement="The theorem uses Lemma 1.",
            markdown_start_offset=200,
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1",
                }
            ],
        ),
    ]

    result = resolve_references(
        statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[2]["references"][0]
    assert resolved_ref["resolution_method"] == "absolute_ambiguous_candidates"
    assert resolved_ref["candidate_resolutions"]
    for candidate in resolved_ref["candidate_resolutions"]:
        assert candidate["locality_field"] == "markdown_start_offset"
        assert candidate["locality_distance"] == 100
        assert "same_part" not in candidate


def test_resolve_references_counts_list_only_resolved_indices_as_resolved() -> None:
    statement = _resolver_statement(
        references=[
            {
                "raw": "previously resolved reference",
                "kind": "relative",
                "resolved_indices": [2, 4],
            }
        ]
    )

    result = resolve_references(
        [statement, _resolver_statement(index=2), _resolver_statement(index=4)],
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    resolved_ref = result.statements[0]["references"][0]
    assert resolved_ref["analysis_status"] == "success"
    assert result.stats["analysis_success_total"] == 1
    assert (
        result.stats["unresolved_resolution_method_counts"].get(
            "non_absolute_unresolved",
            0,
        )
        == 0
    )


def test_resolve_directory_projects_shared_statement_fields(tmp_path) -> None:
    part_path = tmp_path / "paper_part_001.json"
    part_path.write_text(
        json.dumps(
            {
                "source_file": "paper_part_001.md",
                "model": "glm-5",
                "usage": {},
                "reasoning": [],
                "finish_reason": None,
                "raw_response_chars": 0,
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
    assert "part_file" not in statement
    assert "part_statement_index" not in statement


def test_resolve_directory_print_unresolved_omits_part_metadata(
    tmp_path, capsys
) -> None:
    part_path = tmp_path / "paper_part_001.json"
    part_path.write_text(
        json.dumps(
            {
                "source_file": "paper_part_001.md",
                "model": "glm-5",
                "usage": {},
                "reasoning": [],
                "finish_reason": None,
                "raw_response_chars": 0,
                "response": [
                    {
                        "type": "Theorem",
                        "author_label": "1",
                        "system_number": "1",
                        "inferred": False,
                        "statement": "Theorem statement.",
                        "proof": None,
                        "equations": [],
                        "references": [
                            {
                                "raw": "Lemma 99",
                                "kind": "absolute",
                                "citation": None,
                                "target": "99",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    resolve_directory(tmp_path, print_unresolved=True, link_equation_bboxes=False)

    output = capsys.readouterr().out
    assert "idx=0" in output
    assert "raw='Lemma 99'" in output
    assert "part=" not in output
    assert "stmt_local=" not in output
