from __future__ import annotations

import json
from typing import Any

import pytest

from doc_processing.references import resolved_graph, resolver as resolver_module
from doc_processing.references.absolute import _collapse_semantic_candidates
from doc_processing.references.context import (
    ResolutionContext,
    StatementIdentityIndexes,
)
from doc_processing.references.contracts import (
    RESOLVER_STATEMENT_FIELDS,
    ReferenceResolverStatementPayload,
)
from doc_processing.references.resolver import resolve_directory, resolve_references
from doc_processing.references.stats import ResolutionStats
from doc_processing.latex_utils.statements.normalization import normalize_statement_text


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


def _resolution_diagnostic(reference: dict[str, Any]) -> dict[str, Any]:
    diagnostics = reference["candidate_resolutions"]
    assert isinstance(diagnostics, list) and len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic["schema_version"] == "absolute-reference-resolution-v2"
    return diagnostic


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
    assert isinstance(result.stats, ResolutionStats)
    assert [statement["index"] for statement in result.graph.publish()] == [4, 9]


def test_absolute_candidate_equivalence_reuses_pair_and_cluster_work() -> None:
    repeated_body = (
        "Let alpha be positive and suppose the structured hypothesis holds for "
        "every admissible input, so the stated conclusion follows."
    )
    statements = [
        _resolver_statement(index=0, statement=repeated_body, proof=None),
        _resolver_statement(
            index=1,
            statement=repeated_body,
            proof="Proof. Apply the preceding construction.",
        ),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            statement="The first source statement.",
        ),
        _resolver_statement(
            index=3,
            type="Theorem",
            author_label="3",
            statement="The second source statement.",
        ),
    ]
    indexed = {statement["index"]: statement for statement in statements}
    context = ResolutionContext(
        statements=statements,
        statement_by_index=indexed,
        statement_identities=StatementIdentityIndexes({}, {}),
        equation_statement_registry={},
        bbox_index=None,
        statement_norms={
            index: normalize_statement_text(statement["statement"])
            for index, statement in indexed.items()
        },
    )

    first = _collapse_semantic_candidates((0, 1, 2), context)
    prepared_zero = context.statement_content_cache[0]
    prepared_one = context.statement_content_cache[1]
    overlapping = _collapse_semantic_candidates((0, 1, 3), context)
    repeated = _collapse_semantic_candidates((2, 1, 0), context)

    assert [cluster.member_indices for cluster in first] == [(0, 1), (2,)]
    assert [cluster.member_indices for cluster in overlapping] == [(0, 1), (3,)]
    assert repeated == first
    assert set(context.statement_content_cache) == {0, 1}
    assert context.statement_content_cache[0] is prepared_zero
    assert context.statement_content_cache[1] is prepared_one
    assert set(context.semantic_occurrence_cache) == {
        (0, 1),
        (0, 2),
        (1, 2),
        (0, 3),
        (1, 3),
    }
    assert context.semantic_cluster_cache == {
        (0, 1, 2): ((0, 1), (2,)),
        (0, 1, 3): ((0, 1), (3,)),
    }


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
            "statement_location": {"schema_version": "audit-only"},
            "proof_location": {"schema_version": "audit-only"},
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

    assert isinstance(result.stats, ResolutionStats)
    allowed_output_fields = set(RESOLVER_STATEMENT_FIELDS) | {"used_by"}
    forbidden_fields = {
        "part_file",
        "part_statement_index",
        "source_chunk",
        "source_offsets",
        "proof_source_offsets",
        "programmatic_references",
        "reference_audit",
        "statement_location",
        "proof_location",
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
                    "resolution_method": "exact_unique_author_label",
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
                    "resolution_method": "exact_unique_author_label",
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
    assert resolved_ref["resolution_method"] == "exact_unique_author_label"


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


def test_resolve_references_ignores_closest_markdown_offset() -> None:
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

    reference = result.statements[2]["references"][0]
    assert reference["resolved_index"] == 1
    assert reference["resolution_method"] == "duplicate_nearest_index"


def test_resolve_references_uses_index_with_complete_markdown_offsets() -> None:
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
    assert resolved_ref["resolved_index"] == 1
    assert resolved_ref["resolution_method"] == "duplicate_nearest_index"
    diagnostic = _resolution_diagnostic(resolved_ref)
    assert set(diagnostic) == {
        "schema_version",
        "identity",
        "mention_context",
        "guards",
        "outcome",
        "candidates",
    }
    assert diagnostic["outcome"]["selected_index"] == 1
    assert "selected" not in diagnostic["candidates"][0]
    assert set(diagnostic["candidates"][0]) == {
        "index",
        "type",
        "typed_label_suffix_match",
        "semantic_cluster_indices",
        "signed_distance",
        "rank",
        "rejection_reason",
    }


def test_index_locality_ignores_equal_ocr_distance() -> None:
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
            statement="The theorem uses the cited result.",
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
    assert resolved_ref["resolved_index"] == 1
    assert resolved_ref["resolution_method"] == "duplicate_nearest_index"
    diagnostic = _resolution_diagnostic(resolved_ref)
    assert diagnostic["mention_context"]["locality_basis"] == "index"
    assert diagnostic["outcome"]["tie_breaker"] is None


def test_visible_author_label_namespace_wins_over_near_generated_number() -> None:
    statements = [
        _resolver_statement(
            index=0,
            author_label="3",
            system_number="1",
            statement="The visible Lemma 3.",
            markdown_start_offset=10,
        ),
        _resolver_statement(
            index=1,
            author_label="unrelated",
            system_number="3",
            statement="An unrelated generated ordinal.",
            markdown_start_offset=990,
        ),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="4",
            system_number="4",
            statement="Theorem 4 uses Lemma 3.",
            markdown_start_offset=1000,
            references=[
                {
                    "raw": "Lemma 3",
                    "kind": "absolute",
                    "citation": None,
                    "target": "3",
                    "target_identity": {
                        "namespace": "chunk_system_number",
                        "source_part": "part.json",
                        "source_statement_index": 2,
                        "source_system_number": "3",
                        "status": "resolved",
                        "statement_index": 1,
                    },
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

    reference = result.statements[2]["references"][0]
    assert reference["resolved_index"] == 0
    assert reference["resolution_method"] == "exact_unique_author_label"
    assert _resolution_diagnostic(reference)["identity"]["namespace"] == (
        "author_label"
    )


def test_remapped_target_identity_resolves_without_reusing_stale_target() -> None:
    target_identity = {
        "namespace": "chunk_system_number",
        "source_part": "part.json",
        "source_statement_index": 1,
        "source_system_number": "old-7",
        "status": "resolved",
        "statement_index": 0,
    }
    statements = [
        _resolver_statement(
            index=0,
            author_label=None,
            system_number="1",
            statement="The durable target.",
        ),
        _resolver_statement(
            index=1,
            type="Theorem",
            author_label="2",
            system_number="2",
            statement="The theorem uses an earlier result.",
            references=[
                {
                    "raw": "the earlier result",
                    "kind": "absolute",
                    "target": "old-7",
                    "target_identity": target_identity,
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

    reference = result.statements[1]["references"][0]
    assert reference["resolved_index"] == 0
    assert reference["resolution_method"] == "exact_remapped_target"
    assert _resolution_diagnostic(reference)["identity"]["namespace"] == (
        "remapped_target"
    )


def test_remapped_target_candidates_do_not_collapse_from_shared_ocr_span() -> None:
    statements = [
        _resolver_statement(
            index=0,
            author_label=None,
            statement="Durable target.",
            markdown_start_offset=10,
            markdown_end_offset=30,
        ),
        _resolver_statement(
            index=1,
            author_label=None,
            statement="Duplicate durable target.",
            markdown_start_offset=10,
            markdown_end_offset=30,
        ),
        _resolver_statement(
            index=2,
            type="Theorem",
            statement="The theorem uses the durable target.",
            references=[
                {
                    "raw": "the durable target",
                    "kind": "absolute",
                    "target": "old-7",
                    "target_identity": {
                        "namespace": "chunk_system_number",
                        "source_part": "part.json",
                        "source_statement_index": 2,
                        "source_system_number": "old-7",
                        "status": "ambiguous",
                        "candidate_statement_indices": [0, 1],
                    },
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

    reference = result.statements[2]["references"][0]
    diagnostic = _resolution_diagnostic(reference)
    assert reference["resolved_index"] == 1
    assert reference["resolution_method"] == "duplicate_nearest_index"
    assert [
        candidate["semantic_cluster_indices"] for candidate in diagnostic["candidates"]
    ] == [[1], [0]]


def test_generated_number_is_an_explicit_fallback_namespace() -> None:
    statements = [
        _resolver_statement(
            index=0,
            author_label=None,
            system_number="3",
            statement="An unlabeled generated statement.",
        ),
        _resolver_statement(
            index=1,
            type="Theorem",
            author_label="4",
            system_number="4",
            statement="Theorem 4 uses Lemma 3.",
            references=[{"raw": "Lemma 3", "kind": "absolute", "target": None}],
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

    reference = result.statements[1]["references"][0]
    assert reference["resolved_index"] == 0
    assert reference["resolution_method"] == "system_number_fallback"
    assert _resolution_diagnostic(reference)["identity"]["namespace"] == (
        "system_number"
    )


def test_self_candidate_is_removed_before_non_self_duplicate_choice() -> None:
    statements = [
        _resolver_statement(
            index=0,
            author_label="1",
            system_number="1",
            statement="Lemma 1 refers to another Lemma 1.",
            references=[{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],
        ),
        _resolver_statement(
            index=1,
            author_label="1",
            system_number="2",
            statement="The other Lemma 1.",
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

    reference = result.statements[0]["references"][0]
    assert reference["resolved_index"] == 1
    assert reference["resolution_method"] == "exact_unique_author_label"
    assert _resolution_diagnostic(reference)["guards"]["self_removed_indices"] == [0]


def test_author_self_only_does_not_fall_through_to_generated_number() -> None:
    statements = [
        _resolver_statement(
            index=0,
            author_label="3",
            system_number="1",
            statement="Lemma 3 refers to itself.",
            references=[{"raw": "Lemma 3", "kind": "absolute", "target": "3"}],
        ),
        _resolver_statement(
            index=2,
            author_label=None,
            system_number="3",
            statement="An unrelated generated ordinal.",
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

    reference = result.statements[0]["references"][0]
    assert reference["resolved_index"] is None
    assert reference["resolution_method"] == "self_only"
    diagnostic = _resolution_diagnostic(reference)
    assert diagnostic["guards"]["self_removed_indices"] == [0]
    assert diagnostic["candidates"] == []
    assert result.statements[1]["used_by"] == []


def test_shared_ocr_span_does_not_make_distinct_row_a_semantic_self() -> None:
    statements = [
        _resolver_statement(
            index=0,
            statement="Lemma 1 refers to itself.",
            markdown_start_offset=100,
            markdown_end_offset=130,
            references=[{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],
        ),
        _resolver_statement(
            index=1,
            statement="Duplicate extraction of Lemma 1.",
            markdown_start_offset=100,
            markdown_end_offset=130,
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

    reference = result.statements[0]["references"][0]
    assert reference["resolved_index"] == 1
    assert reference["resolution_method"] == "exact_unique_author_label"
    assert result.statements[1]["used_by"][0]["statement_index"] == 0


def test_shared_ocr_span_does_not_erase_remapped_target_identity() -> None:
    target_identity = {
        "namespace": "chunk_system_number",
        "source_part": "part.json",
        "source_statement_index": 0,
        "source_system_number": "old-2",
        "status": "resolved",
        "statement_index": 1,
    }
    statements = [
        _resolver_statement(
            index=0,
            author_label=None,
            statement="The current result.",
            markdown_start_offset=100,
            markdown_end_offset=130,
            references=[
                {
                    "raw": "the current result",
                    "kind": "absolute",
                    "target": "old-2",
                    "target_identity": target_identity,
                }
            ],
        ),
        _resolver_statement(
            index=1,
            author_label=None,
            system_number="2",
            statement="Duplicate extraction of the current result.",
            markdown_start_offset=100,
            markdown_end_offset=130,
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

    reference = result.statements[0]["references"][0]
    assert reference["resolved_index"] == 1
    assert reference["resolution_method"] == "exact_remapped_target"
    assert result.statements[1]["used_by"][0]["statement_index"] == 0


def test_same_span_candidates_remain_distinct_semantic_identities() -> None:
    statements = [
        _resolver_statement(
            index=0,
            statement="One semantic occurrence.",
            markdown_start_offset=100,
            markdown_end_offset=130,
        ),
        _resolver_statement(
            index=1,
            statement="Duplicated extraction record.",
            markdown_start_offset=100,
            markdown_end_offset=130,
        ),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="3",
            references=[{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],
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

    reference = result.statements[2]["references"][0]
    assert reference["resolved_index"] == 1
    assert reference["resolution_method"] == "duplicate_nearest_index"
    diagnostic = _resolution_diagnostic(reference)
    assert [
        candidate["semantic_cluster_indices"] for candidate in diagnostic["candidates"]
    ] == [[1], [0]]


def test_structured_statement_and_proof_restatement_collapse_before_locality() -> None:
    statements = [
        _resolver_statement(
            index=0,
            statement=(
                "Let alpha be positive and suppose the structured hypothesis "
                "holds for every admissible input. Then the conclusion follows."
            ),
            markdown_start_offset=10,
            markdown_end_offset=140,
        ),
        _resolver_statement(
            index=1,
            statement=(
                "Let alpha be positive, and suppose the structured hypothesis "
                "holds for every admissible input. Then the conclusion follows."
            ),
            proof="Proof. Apply the preceding construction.",
            markdown_start_offset=300,
            markdown_end_offset=430,
        ),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="3",
            markdown_start_offset=250,
            references=[{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],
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

    reference = result.statements[2]["references"][0]
    diagnostic = _resolution_diagnostic(reference)
    assert reference["resolved_index"] == 0
    assert reference["resolution_method"] == "exact_unique_author_label"
    assert diagnostic["candidates"][0]["semantic_cluster_indices"] == [0, 1]


def test_proof_like_statement_text_does_not_collapse_named_candidates() -> None:
    statements = [
        _resolver_statement(
            index=0,
            type="Proposition",
            author_label="2.8",
            system_number="2.8",
            statement="The main proposition has a deliberately distinct body.",
            proof=None,
        ),
        _resolver_statement(
            index=1,
            type="Proposition",
            author_label="2.8",
            system_number="61",
            statement="Proof of Proposition 2.8.",
            proof="A projected proof occurrence.",
        ),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="3",
            system_number="3",
            references=[
                {"raw": "Proposition 2.8", "kind": "absolute", "target": "2.8"}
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

    reference = result.statements[2]["references"][0]
    diagnostic = _resolution_diagnostic(reference)
    assert reference["resolved_index"] == 1
    assert sorted(
        candidate["semantic_cluster_indices"] for candidate in diagnostic["candidates"]
    ) == [[0], [1]]


def test_identical_text_at_distinct_locations_does_not_prove_equivalence() -> None:
    statements = [
        _resolver_statement(
            index=0,
            statement="A genuinely repeated statement.",
            markdown_start_offset=10,
            markdown_end_offset=40,
        ),
        _resolver_statement(
            index=1,
            statement="A genuinely repeated statement.",
            markdown_start_offset=100,
            markdown_end_offset=130,
        ),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="3",
            markdown_start_offset=90,
            references=[{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],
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

    reference = result.statements[2]["references"][0]
    diagnostic = _resolution_diagnostic(reference)
    assert reference["resolved_index"] == 1
    assert reference["resolution_method"] == "duplicate_nearest_index"
    assert [
        candidate["semantic_cluster_indices"] for candidate in diagnostic["candidates"]
    ] == [[1], [0]]


def test_duplicate_locality_ignores_partial_ocr_coordinates() -> None:
    statements = [
        _resolver_statement(
            index=0,
            statement="Line-near lemma.",
            markdown_start_offset=10,
            markdown_start_line=90,
        ),
        _resolver_statement(
            index=1,
            statement="Index-near but line-far lemma.",
            markdown_start_line=10,
        ),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="3",
            markdown_start_offset=1000,
            markdown_start_line=100,
            references=[{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],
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

    reference = result.statements[2]["references"][0]
    assert reference["resolved_index"] == 1
    assert reference["resolution_method"] == "duplicate_nearest_index"
    assert (
        _resolution_diagnostic(reference)["mention_context"]["locality_basis"]
        == "index"
    )


def test_synthetic_mention_coordinates_do_not_drive_locality() -> None:
    statements = [
        _resolver_statement(index=0, markdown_start_offset=100),
        _resolver_statement(index=1, markdown_start_offset=250),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="3",
            statement="0123456789Lemma 1 is used here.",
            markdown_start_offset=100,
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "target": "1",
                    "mention_markdown_offset": 240,
                    "mention_markdown_line": 999,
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

    reference = result.statements[2]["references"][0]
    assert reference["resolved_index"] == 1
    assert _resolution_diagnostic(reference)["mention_context"]["locality_origin"] == (
        "statement_index"
    )
    assert "mention_markdown_offset" not in reference
    assert "mention_markdown_line" not in reference


def test_explicit_following_direction_controls_duplicate_choice() -> None:
    statements = [
        _resolver_statement(index=0, markdown_start_offset=190),
        _resolver_statement(index=3, markdown_start_offset=260),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="3",
            markdown_start_offset=200,
            references=[
                {
                    "raw": "the following Lemma 1",
                    "kind": "absolute",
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

    reference = result.statements[2]["references"][0]
    assert reference["resolved_index"] == 3
    assert reference["resolution_method"] == "duplicate_direction_tiebreak"
    diagnostic = _resolution_diagnostic(reference)
    assert diagnostic["mention_context"]["direction"] == "following"
    assert diagnostic["outcome"]["tie_breaker"] == "explicit_following"
    rejected = next(
        candidate for candidate in diagnostic["candidates"] if candidate["index"] == 0
    )
    assert rejected["rejection_reason"] == "direction_mismatch"


def test_explicit_previous_direction_can_choose_farther_preceding_duplicate() -> None:
    statements = [
        _resolver_statement(index=0, markdown_start_offset=100),
        _resolver_statement(index=3, markdown_start_offset=210),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="3",
            statement="The theorem cites a result.",
            markdown_start_offset=200,
            references=[
                {
                    "raw": "the previous Lemma 1",
                    "kind": "absolute",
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

    reference = result.statements[2]["references"][0]
    assert reference["resolved_index"] == 0
    assert reference["resolution_method"] == "duplicate_direction_tiebreak"
    diagnostic = _resolution_diagnostic(reference)
    assert diagnostic["mention_context"]["direction"] == "preceding"
    assert diagnostic["outcome"]["runner_up_gap"] == -1


def test_equal_ocr_coordinates_do_not_create_a_semantic_tie() -> None:
    statements = [
        _resolver_statement(index=0, markdown_start_line=5),
        _resolver_statement(index=1, markdown_start_line=5),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="3",
            statement="The theorem cites a result.",
            markdown_start_line=10,
            references=[{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],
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

    reference = result.statements[2]["references"][0]
    assert reference["resolved_index"] == 1
    assert reference["resolution_method"] == "duplicate_nearest_index"
    assert "resolution_confidence" not in reference
    assert _resolution_diagnostic(reference)["outcome"]["tie_breaker"] is None


def test_missing_offsets_and_lines_fall_back_uniformly_to_indices() -> None:
    statements = [
        _resolver_statement(index=0, markdown_start_offset=100),
        _resolver_statement(index=5, markdown_start_line=2),
        _resolver_statement(
            index=6,
            type="Theorem",
            author_label="2",
            system_number="3",
            references=[{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],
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

    reference = result.statements[2]["references"][0]
    assert reference["resolved_index"] == 5
    assert reference["resolution_method"] == "duplicate_nearest_index"
    assert (
        _resolution_diagnostic(reference)["mention_context"]["locality_basis"]
        == "index"
    )


def test_duplicate_statement_graph_is_independent_of_ocr_location() -> None:
    semantic_rows = [
        _resolver_statement(index=0, statement="First Lemma 1 occurrence."),
        _resolver_statement(index=1, statement="Second Lemma 1 occurrence."),
        _resolver_statement(
            index=2,
            type="Theorem",
            author_label="2",
            system_number="2",
            statement="Theorem 2 uses Lemma 1.",
            references=[{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],
        ),
    ]
    location_variants = (
        ((900, 930), (100, 130), (1000, 1040)),
        ((100, 130), (900, 930), (500, 540)),
        (None, None, None),
        ((900, 930), (100, 130), None),
        (None, None, (500, 540)),
        ((900, None), (None, 130), (500, None)),
    )
    graph_snapshots: list[tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]] = []
    for spans in location_variants:
        statements = [dict(row) for row in semantic_rows]
        for statement, span in zip(statements, spans, strict=True):
            if span is not None:
                statement["markdown_start_offset"] = span[0]
                statement["markdown_end_offset"] = span[1]
        result = resolve_references(
            statements,
            bbox_index=None,
            link_equation_bboxes=False,
            bbox_near_window=40,
            bbox_global_fallback=True,
            bbox_anchor_topk=3,
        )
        graph_snapshots.append(
            (
                [statement["references"] for statement in result.statements],
                [statement["used_by"] for statement in result.statements],
            )
        )

    assert graph_snapshots[1:] == graph_snapshots[:1] * (len(location_variants) - 1)
    reference = graph_snapshots[0][0][2][0]
    assert reference["resolved_index"] == 1
    assert reference["resolution_method"] == "duplicate_nearest_index"


def test_external_citation_locator_never_creates_same_document_edge() -> None:
    statements = [
        _resolver_statement(index=0),
        _resolver_statement(
            index=1,
            type="Theorem",
            author_label="2",
            system_number="2",
            references=[
                {
                    "raw": "Lemma 1 in [AB12]",
                    "kind": "absolute",
                    "citation": "AB12",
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

    reference = result.statements[1]["references"][0]
    assert reference["resolved_index"] is None
    assert reference["resolution_method"] == "external_locator"
    assert result.statements[0]["used_by"] == []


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
    raw_stats = result.stats.as_raw_dict()
    assert raw_stats["analysis_success_total"] == 1
    assert (
        raw_stats["unresolved_resolution_method_counts"].get(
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
