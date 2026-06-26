from __future__ import annotations

from typing import Any

import pytest

from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.audit_config import (
    ReferenceFuzzyConfig,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.audit import (
    audit_references_for_statement,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.locator_matching import (
    build_locator_candidate_edges,
    locator_similarity,
    ordered_fuzzy_match,
)


def _statement(**overrides: Any) -> dict[str, Any]:
    statement: dict[str, Any] = {
        "type": "Remark",
        "author_label": "1",
        "system_number": "1",
        "inferred": False,
        "statement": "Remark.",
        "proof": None,
        "equations": [],
        "references": [],
    }
    statement.update(overrides)
    return statement


def _statement_entry(statement_type: str, locator: str) -> dict[str, str]:
    return {
        "category": "statement",
        "statement_type": statement_type,
        "locator": locator,
        "signature": f"statement:{statement_type}|{locator}",
        "raw": f"{statement_type.title()} {locator}",
    }


def test_build_locator_candidate_edges_accepts_custom_predicate() -> None:
    structured = [_statement_entry("theorem", "2.10")]
    programmatic = [_statement_entry("theorem", "2.20")]

    edges = build_locator_candidate_edges(
        structured,
        programmatic,
        score_is_eligible=lambda score: score["composite"] >= 50.0,
    )

    assert len(edges) == 1
    assert edges[0]["score"]["composite"] == 51.25


def test_ordered_fuzzy_match_accepts_configured_thresholds() -> None:
    structured = [_statement_entry("theorem", "2.10.1")]
    programmatic = [_statement_entry("theorem", "2.10.2")]
    strict_config = ReferenceFuzzyConfig(
        ambig_min_composite=98.0,
        ambig_min_edit=98.0,
        high_min_composite=99.0,
        high_min_edit=99.0,
        margin_min=8.0,
    )

    remaining_structured, remaining_programmatic, mismatches, ambiguities = (
        ordered_fuzzy_match(
            structured,
            programmatic,
            strict_config,
        )
    )

    assert mismatches == []
    assert ambiguities == []
    assert remaining_structured == structured
    assert remaining_programmatic == programmatic


def test_locator_similarity_rejects_missing_or_empty_locators() -> None:
    with pytest.raises(ValueError, match="left locator must be a non-empty string"):
        locator_similarity(None, "2.1")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="left locator must be a non-empty string"):
        locator_similarity("", "2.1")


def test_locator_similarity_scores_valid_near_match() -> None:
    score = locator_similarity("3.21", "3.20")

    assert score["single_segment_numeric_typo"] is True
    assert score["differing_segment_delta"] == 1


def test_reference_audit_reports_ambiguous_near_matches() -> None:
    structured_refs = [
        {
            "raw": "Theorem 3.21",
            "kind": "absolute",
            "citation": None,
            "target": "3.21",
        },
        {
            "raw": "Theorem 5.20",
            "kind": "absolute",
            "citation": None,
            "target": "5.20",
        },
    ]

    _programmatic_refs, audit = audit_references_for_statement(
        _statement(
            proof="By Theorem 3.20 and Theorem 4.20 we conclude.",
            references=structured_refs,
        ),
        structured_refs,
    )

    assert audit["same_type_wrong_locator_total"] == 1
    assert audit["ambiguous_total"] == 1
    assert audit["structured_only_total"] == 0
    assert audit["programmatic_only_total"] == 0
    ambiguous = [
        item for item in audit["mismatches"] if item["issue_type"] == "ambiguous"
    ]
    assert len(ambiguous) == 1
    assert ambiguous[0]["structured_identities"] == ["statement:theorem|5.20"]
    assert ambiguous[0]["programmatic_identities"] == ["statement:theorem|4.20"]


def test_reference_audit_semantic_locator_requires_matching_citation_items() -> None:
    structured_refs = [
        {
            "raw": "Synthetic Amber-Violet counting theorem [Other24, 3.21]",
            "kind": "semantic",
            "citation": "[Other24]",
            "target": None,
            "citation_items": ["Other24"],
            "citation_statement_type": "theorem",
            "citation_statement_number": "3.21",
            "citation_locator": "3.21",
            "citation_reference": True,
        }
    ]

    _programmatic_refs, audit = audit_references_for_statement(
        _statement(
            proof=(
                "By Synthetic Amber-Violet counting theorem [Fixture11, 3.20] "
                "we conclude."
            ),
            references=structured_refs,
        ),
        structured_refs,
    )

    assert audit["same_type_wrong_locator_total"] == 0
    assert audit["ambiguous_total"] == 0
    assert audit["structured_only_total"] == 1
    assert audit["programmatic_only_total"] == 1


def test_reference_audit_equation_fuzzy_matching_and_ambiguity() -> None:
    structured_refs = [
        {
            "raw": "(3.21)",
            "kind": "absolute",
            "citation": None,
            "target": None,
            "equation_labels": ["3.21"],
            "equation_reference": True,
        },
        {
            "raw": "(5.20)",
            "kind": "absolute",
            "citation": None,
            "target": None,
            "equation_labels": ["5.20"],
            "equation_reference": True,
        },
    ]

    _programmatic_refs, audit = audit_references_for_statement(
        _statement(proof="See (3.20) and (4.20).", references=structured_refs),
        structured_refs,
    )

    assert audit["same_type_wrong_locator_total"] == 1
    assert audit["ambiguous_total"] == 1


def test_reference_audit_structured_group_members_match_atomic_mentions() -> None:
    structured_refs = [
        {
            "raw": "Proposition 4.1",
            "kind": "absolute",
            "citation": None,
            "target": "4.1",
        },
        {"raw": "Remark 4.2", "kind": "absolute", "citation": None, "target": "4.2"},
    ]

    _programmatic_refs, audit = audit_references_for_statement(
        _statement(
            proof="By Proposition 4.1 and Remark 4.2 we conclude.",
            references=structured_refs,
        ),
        structured_refs,
    )

    assert audit["exact_match_total"] == 2
    assert audit["same_type_wrong_locator_total"] == 0
    assert audit["structured_only_total"] == 0
    assert audit["programmatic_only_total"] == 0


def test_reference_audit_structured_group_member_reports_wrong_member_individually() -> (
    None
):
    structured_refs = [
        {
            "raw": "Proposition 4.1",
            "kind": "absolute",
            "citation": None,
            "target": "4.1",
        },
        {
            "raw": "Remark 3.21",
            "kind": "absolute",
            "citation": None,
            "target": "3.21",
        },
    ]

    _programmatic_refs, audit = audit_references_for_statement(
        _statement(
            proof="By Proposition 4.1 and Remark 3.20 we conclude.",
            references=structured_refs,
        ),
        structured_refs,
    )

    assert audit["exact_match_total"] == 1
    assert audit["same_type_wrong_locator_total"] == 1
    assert audit["structured_only_total"] == 0
    assert audit["programmatic_only_total"] == 0
    wrong_locator = [
        item
        for item in audit["mismatches"]
        if item["issue_type"] == "same_type_wrong_locator"
    ]
    assert len(wrong_locator) == 1
    assert wrong_locator[0]["structured_identity"] == "statement:remark|3.21"
    assert wrong_locator[0]["programmatic_identity"] == "statement:remark|3.20"
