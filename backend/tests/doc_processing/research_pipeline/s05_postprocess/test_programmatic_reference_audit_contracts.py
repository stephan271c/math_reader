from __future__ import annotations

from typing import Any

import pytest

from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.audit import (
    attach_reference_audits_to_statements,
    audit_comparable_reference_entries_v1,
    audit_references_for_statement,
    audit_references_for_statement_v1,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.audit_config import (
    LEGACY_REFERENCE_AUDIT_POLICY_ID,
    RELATION_REFERENCE_AUDIT_POLICY_ID,
    ReferenceFuzzyConfig,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.comparable_entries import (
    RelationComparableReferenceEntryPayload,
    build_mismatch_record,
    structured_comparable_entries_from_validations,
    to_programmatic_comparable_entries,
    to_programmatic_reference_identities,
    to_relation_structured_comparable_entries,
    to_structured_comparable_entries,
    validate_structured_reference_for_audit,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.locator_matching import (
    build_locator_candidate_edges,
    locator_similarity,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.semantic_extraction import (
    extract_programmatic_references,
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


def _comparison_signatures(refs: list[dict[str, Any]]) -> list[str]:
    return sorted(
        identity["signature"]
        for ref in refs
        for identity in ref.get("comparison_identities", [])
    )


def _statement_identity(statement_type: str, locator: str) -> dict[str, Any]:
    return {
        "category": "statement",
        "signature": f"statement:{statement_type}|{locator}",
        "statement_type": statement_type,
        "locator": locator,
    }


def _semantic_locator_payload(
    statement_type: str,
    locator: str,
    citation_items: list[str],
) -> dict[str, Any]:
    citations = "|".join(citation_items)
    return {
        "category": "semantic_locator",
        "signature": f"semantic_locator:{statement_type}|{locator}|{citations}",
        "statement_type": statement_type,
        "locator": locator,
        "citation_items": citation_items,
    }


def _relation_entry(
    origin: str,
    locator: str | None,
    occurrence_index: int,
    *,
    category: str = "statement",
    statement_type: str | None = "theorem",
    raw_locator: str | None = None,
    citation_items: list[str] | None = None,
) -> RelationComparableReferenceEntryPayload:
    if category == "equation":
        signature = f"equation:{locator or ''}"
    elif category == "semantic_locator":
        citations = "|".join(citation_items or [])
        signature = f"semantic_locator:{statement_type}|{locator or ''}|{citations}"
    else:
        signature = f"statement:{statement_type}|{locator or ''}"
    entry: RelationComparableReferenceEntryPayload = {
        "origin": origin,  # type: ignore[typeddict-item]
        "raw": f"{statement_type or category} {raw_locator or locator or ''}".strip(),
        "raw_locator": raw_locator if raw_locator is not None else locator,
        "category": category,
        "signature": signature,
        "normalized_identity": signature.split(":", 1)[1],
        "source_field": "structured" if origin == "structured" else "statement",
        "occurrence_index": occurrence_index,
    }
    if statement_type is not None:
        entry["statement_type"] = statement_type
    if locator is not None:
        entry["locator"] = locator
    if citation_items is not None:
        entry["citation_items"] = citation_items
    return entry


def _structured_suggestions(audit: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in audit["suggestions"] if item["side"] == "structured"]


def test_public_comparable_helpers_emit_legacy_shapes() -> None:
    ref = {"raw": "Lemma 2.1", "kind": "absolute", "citation": None, "target": "2.1"}

    identities = to_programmatic_reference_identities(ref)
    assert identities == [_statement_identity("lemma", "2.1")]

    entries = to_structured_comparable_entries([ref])
    assert entries == [
        {
            "origin": "structured",
            "raw": "Lemma 2.1",
            "category": "statement",
            "signature": "statement:lemma|2.1",
            "normalized_identity": "lemma|2.1",
            "statement_type": "lemma",
            "locator": "2.1",
        }
    ]

    mismatch = build_mismatch_record(
        issue_type="same_type_wrong_locator",
        structured_entry=entries[0],
        programmatic_entry={
            **entries[0],
            "raw": "Lemma 2.2",
            "signature": "statement:lemma|2.2",
        },
        match_confidence="high",
        match_score={"composite": 92.0},
        structured_best_alternative_margin=1.23456,
        programmatic_best_alternative_margin=2.34567,
    )
    assert mismatch == {
        "issue_type": "same_type_wrong_locator",
        "structured_raw": "Lemma 2.1",
        "programmatic_raw": "Lemma 2.2",
        "structured_identity": "statement:lemma|2.1",
        "programmatic_identity": "statement:lemma|2.2",
        "match_confidence": "high",
        "match_score": {"composite": 92.0},
        "structured_best_alternative_margin": 1.2346,
        "programmatic_best_alternative_margin": 2.3457,
    }


def test_public_programmatic_reference_extraction_import_and_shape() -> None:
    refs = extract_programmatic_references(
        {
            "type": "Theorem",
            "author_label": "1",
            "system_number": "1",
            "equations": [],
            "statement": "Theorem 1. By Lemma 2.1, the claim follows.",
            "proof": None,
        }
    )

    assert refs
    assert refs[0]["raw"] == "Lemma 2.1"
    assert refs[0]["source_field"] == "statement"
    assert refs[0]["comparison_identities"] == [_statement_identity("lemma", "2.1")]


def test_programmatic_reference_extraction_reads_absolute_refs_from_proof() -> None:
    refs = extract_programmatic_references(
        _statement(proof="By Theorem 1 we conclude.")
    )

    assert len(refs) == 1
    ref = refs[0]
    assert ref["raw"] == "Theorem 1"
    assert ref["source_field"] == "proof"
    assert ref["parsed_statement_type"] == "theorem"
    assert ref["parsed_statement_number"] == "1"


def test_programmatic_reference_extraction_reads_equations_and_suppresses_self_refs() -> (
    None
):
    refs = extract_programmatic_references(
        _statement(proof="See (2.3) for the estimate.", equations=[])
    )
    self_refs = extract_programmatic_references(
        _statement(proof="By (1.1) we conclude.", equations=["1.1"])
    )

    assert refs[0]["equation_labels"] == ["2.3"]
    assert self_refs == []


def test_programmatic_reference_extraction_reads_semantic_locators() -> None:
    refs = extract_programmatic_references(
        _statement(
            proof=(
                "By Synthetic Amber-Violet counting theorem [Fixture11, 3.6] "
                "we conclude."
            )
        )
    )

    assert len(refs) == 1
    ref = refs[0]
    assert ref["raw"] == "Synthetic Amber-Violet counting theorem [Fixture11, 3.6]"
    assert ref["source_field"] == "proof"
    assert ref["citation_items"] == ["Fixture11"]
    assert ref["comparison_identities"] == [
        _semantic_locator_payload("theorem", "3.6", ["Fixture11"])
    ]


def test_programmatic_reference_extraction_reads_grouped_assumption_ranges() -> None:
    refs = extract_programmatic_references(
        _statement(proof="Under Assumptions 1-3 and Theorems 2.1 and 2.2 we conclude.")
    )

    assert _comparison_signatures(refs) == [
        "statement:assumption|1",
        "statement:assumption|2",
        "statement:assumption|3",
        "statement:theorem|2.1",
        "statement:theorem|2.2",
    ]


def test_programmatic_reference_extraction_reads_appendix_equation_mentions() -> None:
    refs = extract_programmatic_references(
        _statement(proof="System (2.1) follows from (B.6) and (B.7).")
    )

    labels = sorted({label for ref in refs for label in ref.get("equation_labels", [])})
    assert labels == ["2.1", "b.6", "b.7"]


def test_programmatic_reference_extraction_reads_citation_local_locator() -> None:
    refs = extract_programmatic_references(_statement(proof="See [15, Theorem 6]."))

    assert len(refs) == 1
    ref = refs[0]
    assert ref["raw"] == "[15, Theorem 6]"
    assert ref["citation_items"] == ["15"]
    assert ref["comparison_identities"] == [
        _semantic_locator_payload("theorem", "6", ["15"])
    ]


def test_programmatic_reference_extraction_rejects_prose_polluted_locator() -> None:
    refs = extract_programmatic_references(
        _statement(proof="By [HK19, computation, Corollary 5.7] we conclude.")
    )

    assert refs == []


def test_reference_audit_for_statement_returns_contract_shape() -> None:
    statement: dict[str, Any] = {
        "type": "Theorem",
        "author_label": "1",
        "system_number": "1",
        "inferred": False,
        "equations": [],
        "statement": "Theorem 1. By Lemma 2.1, the claim follows.",
        "proof": None,
        "references": [],
    }

    programmatic_refs, audit = audit_references_for_statement(statement, [])

    assert set(audit) == {
        "structured_comparable_reference_total",
        "programmatic_reference_total",
        "exact_match_total",
        "same_type_wrong_locator_total",
        "same_locator_wrong_type_total",
        "ambiguous_total",
        "structured_only_total",
        "programmatic_only_total",
        "mismatches",
    }
    assert audit["programmatic_reference_total"] == 1
    assert audit["programmatic_only_total"] == 1
    assert audit["mismatches"] == [
        {
            "issue_type": "programmatic_only",
            "structured_raw": None,
            "programmatic_raw": "Lemma 2.1",
            "structured_identity": None,
            "programmatic_identity": "statement:lemma|2.1",
        }
    ]

    assert len(programmatic_refs) == 1
    programmatic_ref = programmatic_refs[0]
    assert programmatic_ref["raw"] == "Lemma 2.1"
    assert programmatic_ref["kind"] == "absolute"
    assert programmatic_ref["citation"] is None
    assert programmatic_ref["target"] == "2.1"
    assert programmatic_ref["source_field"] == "statement"
    assert programmatic_ref["parsed_statement_type"] == "lemma"
    assert programmatic_ref["parsed_statement_number"] == "2.1"
    assert programmatic_ref["comparison_identities"] == [
        _statement_identity("lemma", "2.1")
    ]
    assert isinstance(programmatic_ref["_textual_absolute"], bool)
    assert isinstance(programmatic_ref["_confidence_tier"], str)

    programmatic_entries = to_programmatic_comparable_entries(programmatic_refs)
    assert programmatic_entries == [
        {
            "origin": "programmatic",
            "raw": "Lemma 2.1",
            "category": "statement",
            "signature": "statement:lemma|2.1",
            "normalized_identity": "lemma|2.1",
            "statement_type": "lemma",
            "locator": "2.1",
            "source_field": "statement",
        }
    ]
    for key in ("origin", "raw", "category", "signature", "normalized_identity"):
        assert isinstance(programmatic_entries[0][key], str)


def test_reference_audit_uses_explicit_comparable_entry_semantics() -> None:
    statement: dict[str, Any] = {
        "type": "Theorem",
        "author_label": "1",
        "system_number": "1",
        "inferred": False,
        "equations": [],
        "statement": "Theorem 1. By Lemma 2.1, the claim follows.",
        "proof": None,
        "references": [
            {
                "raw": "Lemma 2.1",
                "kind": "absolute",
                "citation": None,
                "target": "2.1",
            }
        ],
    }
    structured_refs = statement["references"]

    programmatic_refs, audit = audit_references_for_statement(
        statement,
        structured_refs,
    )

    assert programmatic_refs == [
        {
            "raw": "Lemma 2.1",
            "kind": "absolute",
            "citation": None,
            "target": "2.1",
            "source_field": "statement",
            "_confidence_tier": "high",
            "_parsed_label": "2.1",
            "_parsed_type": "lemma",
            "_textual_absolute": True,
            "parsed_statement_type": "lemma",
            "parsed_statement_number": "2.1",
            "comparison_identities": [_statement_identity("lemma", "2.1")],
        }
    ]
    assert to_structured_comparable_entries(structured_refs) == [
        {
            "origin": "structured",
            "raw": "Lemma 2.1",
            "category": "statement",
            "signature": "statement:lemma|2.1",
            "normalized_identity": "lemma|2.1",
            "statement_type": "lemma",
            "locator": "2.1",
        }
    ]
    assert to_programmatic_comparable_entries(programmatic_refs) == [
        {
            "origin": "programmatic",
            "raw": "Lemma 2.1",
            "category": "statement",
            "signature": "statement:lemma|2.1",
            "normalized_identity": "lemma|2.1",
            "statement_type": "lemma",
            "locator": "2.1",
            "source_field": "statement",
        }
    ]
    assert audit == {
        "structured_comparable_reference_total": 1,
        "programmatic_reference_total": 1,
        "exact_match_total": 1,
        "same_type_wrong_locator_total": 0,
        "same_locator_wrong_type_total": 0,
        "ambiguous_total": 0,
        "structured_only_total": 0,
        "programmatic_only_total": 0,
        "mismatches": [],
    }


def test_reference_audit_preserves_programmatic_citation_metadata_shape() -> None:
    statement: dict[str, Any] = {
        "type": "Theorem",
        "author_label": "1",
        "system_number": "1",
        "inferred": False,
        "equations": [],
        "statement": "Theorem 1. See [Theorem 2.1, AB16].",
        "proof": None,
        "references": [],
    }

    programmatic_refs, audit = audit_references_for_statement(statement, [])

    assert audit["programmatic_reference_total"] == 1
    assert audit["programmatic_only_total"] == 1

    assert len(programmatic_refs) == 1
    ref = programmatic_refs[0]
    assert ref["raw"] == "[Theorem 2.1, AB16]"
    assert ref["kind"] == "semantic"
    assert ref["citation_items"] == ["AB16"]
    assert ref["citation_locator"] == "2.1"
    assert ref["comparison_identities"] == [
        _semantic_locator_payload("theorem", "2.1", ["AB16"])
    ]

    programmatic_entries = to_programmatic_comparable_entries(programmatic_refs)
    assert programmatic_entries == [
        {
            "origin": "programmatic",
            "raw": "[Theorem 2.1, AB16]",
            "category": "semantic_locator",
            "signature": "semantic_locator:theorem|2.1|AB16",
            "normalized_identity": "theorem|2.1|AB16",
            "statement_type": "theorem",
            "locator": "2.1",
            "citation_items": ["AB16"],
            "source_field": "statement",
        }
    ]


def test_reference_audit_reports_exact_and_mismatch_buckets() -> None:
    exact_refs = [
        {"raw": "Lemma 1", "kind": "absolute", "citation": None, "target": "1"}
    ]
    _programmatic_refs, exact = audit_references_for_statement(
        _statement(proof="By Lemma 1 we conclude.", references=exact_refs),
        exact_refs,
    )

    wrong_locator_refs = [
        {
            "raw": "Lemma 3.21",
            "kind": "absolute",
            "citation": None,
            "target": "3.21",
        }
    ]
    _programmatic_refs, wrong_locator = audit_references_for_statement(
        _statement(
            proof="By Lemma 3.20 we conclude.",
            references=wrong_locator_refs,
        ),
        wrong_locator_refs,
    )

    wrong_type_refs = [
        {
            "raw": "Definition 2.1",
            "kind": "absolute",
            "citation": None,
            "target": "2.1",
        }
    ]
    _programmatic_refs, wrong_type = audit_references_for_statement(
        _statement(proof="By Lemma 2.1 we conclude.", references=wrong_type_refs),
        wrong_type_refs,
    )

    structured_only_refs = [
        {"raw": "Theorem 8", "kind": "absolute", "citation": None, "target": "8"}
    ]
    _programmatic_refs, structured_only = audit_references_for_statement(
        _statement(proof="No reference in text.", references=structured_only_refs),
        structured_only_refs,
    )

    _programmatic_refs, programmatic_only = audit_references_for_statement(
        _statement(proof="By Theorem 9 we conclude."),
        [],
    )

    assert exact["exact_match_total"] == 1
    assert wrong_locator["same_type_wrong_locator_total"] == 1
    assert wrong_locator["mismatches"][0]["issue_type"] == "same_type_wrong_locator"
    assert wrong_locator["mismatches"][0]["structured_identity"] == (
        "statement:lemma|3.21"
    )
    assert wrong_locator["mismatches"][0]["programmatic_identity"] == (
        "statement:lemma|3.20"
    )
    assert wrong_locator["mismatches"][0]["match_confidence"] == "high"
    assert wrong_locator["mismatches"][0]["match_score"]["composite"] > 88.0
    assert wrong_type["same_locator_wrong_type_total"] == 1
    assert wrong_type["mismatches"][0]["issue_type"] == "same_locator_wrong_type"
    assert wrong_type["mismatches"][0]["structured_identity"] == (
        "statement:definition|2.1"
    )
    assert wrong_type["mismatches"][0]["programmatic_identity"] == (
        "statement:lemma|2.1"
    )
    assert structured_only["structured_only_total"] == 1
    assert structured_only["mismatches"][0]["issue_type"] == "structured_only"
    assert programmatic_only["programmatic_only_total"] == 1
    assert programmatic_only["mismatches"][0]["issue_type"] == "programmatic_only"


def test_reference_audit_totals_fold_across_statements() -> None:
    statements = [
        _statement(
            proof="By Lemma 1 we conclude.",
            references=[
                {"raw": "Lemma 1", "kind": "absolute", "citation": None, "target": "1"}
            ],
        ),
        _statement(
            proof="By Lemma 3.20 we conclude.",
            references=[
                {
                    "raw": "Lemma 3.21",
                    "kind": "absolute",
                    "citation": None,
                    "target": "3.21",
                }
            ],
        ),
        _statement(proof="By Theorem 9 we conclude."),
    ]

    totals = attach_reference_audits_to_statements(statements)

    assert totals == {
        "programmatic_reference_total": 3,
        "structured_comparable_reference_total": 2,
        "exact_match_total": 1,
        "same_type_wrong_locator_total": 1,
        "same_locator_wrong_type_total": 0,
        "ambiguous_total": 0,
        "structured_only_total": 0,
        "programmatic_only_total": 1,
    }


def test_attach_reference_audits_rejects_non_list_references() -> None:
    statements = [_statement(references={"raw": "Lemma 1"})]

    with pytest.raises(ValueError, match=r"statement\[0\]\.references must be a list"):
        attach_reference_audits_to_statements(statements)


def test_attach_reference_audits_rejects_non_mapping_reference_item() -> None:
    statements = [_statement(references=["bad"])]

    with pytest.raises(
        ValueError, match=r"statement\[0\]\.references\[0\] must be a mapping"
    ):
        attach_reference_audits_to_statements(statements)


@pytest.mark.parametrize(
    "ref",
    [
        {
            "raw": "not a reference",
            "kind": "absolute",
            "citation": None,
            "target": None,
        },
    ],
)
def test_attach_reference_audits_rejects_structured_refs_without_identity(
    ref: dict[str, Any],
) -> None:
    statements = [_statement(references=[ref])]

    with pytest.raises(
        ValueError,
        match=(
            r"statement\[0\]\.references\[0\] must carry a valid structured "
            "reference identity"
        ),
    ):
        attach_reference_audits_to_statements(statements)


def test_attach_reference_audits_accepts_explicit_unlinked_non_comparable_ref() -> None:
    statements = [
        _statement(
            proof="No reference.",
            references=[
                {
                    "raw": r"\ref{missing}",
                    "kind": "absolute",
                    "citation": None,
                    "_ref_label": "missing",
                    "target": None,
                    "target_collection": None,
                    "target_index": None,
                    "resolution_status": "unlinked",
                    "orphaned": True,
                    "orphan_reason": "not_found",
                }
            ],
        )
    ]

    totals = attach_reference_audits_to_statements(statements)

    assert totals["structured_comparable_reference_total"] == 0
    assert (
        statements[0]["reference_audit"]["structured_comparable_reference_total"] == 0
    )


def test_attach_reference_audits_derives_identity_without_kind_validation() -> None:
    statements = [
        _statement(
            proof="By Lemma 1 we conclude.",
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": 3,
                    "target": "1",
                }
            ],
        )
    ]

    totals = attach_reference_audits_to_statements(statements)

    assert totals["structured_comparable_reference_total"] == 1
    assert totals["exact_match_total"] == 1


def test_attach_reference_audits_derives_identity_with_unknown_kind() -> None:
    statements = [
        _statement(
            proof="By Lemma 1 we conclude.",
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": "nonsense",
                    "target": "1",
                }
            ],
        )
    ]

    totals = attach_reference_audits_to_statements(statements)

    assert totals["structured_comparable_reference_total"] == 1
    assert totals["exact_match_total"] == 1


def test_structured_reference_audit_rejects_malformed_comparison_identity() -> None:
    with pytest.raises(
        ValueError,
        match=(
            r"structured_refs\[0\] comparison_identities\[0\] signature "
            r"must match canonical identity 'statement:lemma\|1'"
        ),
    ):
        audit_references_for_statement(
            _statement(),
            [
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1",
                    "comparison_identities": [
                        {
                            "category": "statement",
                            "signature": "statement:lemma|2",
                            "statement_type": "lemma",
                            "locator": "1",
                        }
                    ],
                }
            ],
        )


def test_structured_comparable_expansion_uses_readable_identity_fields() -> None:
    assert to_structured_comparable_entries(
        [{"raw": "Lemma 1", "kind": "nonsense", "target": "1"}]
    ) == [
        {
            "origin": "structured",
            "raw": "Lemma 1",
            "category": "statement",
            "signature": "statement:lemma|1",
            "normalized_identity": "lemma|1",
            "statement_type": "lemma",
            "locator": "1",
        }
    ]


def test_structured_reference_audit_validator_returns_comparable_entries() -> None:
    validation = validate_structured_reference_for_audit(
        {"raw": "Lemma 2.1", "kind": "absolute", "citation": None, "target": "2.1"},
        context="structured_refs[0]",
    )

    assert validation["state"] == "comparable"
    assert structured_comparable_entries_from_validations([validation]) == [
        {
            "origin": "structured",
            "raw": "Lemma 2.1",
            "category": "statement",
            "signature": "statement:lemma|2.1",
            "normalized_identity": "lemma|2.1",
            "statement_type": "lemma",
            "locator": "2.1",
        }
    ]


def test_attach_reference_audits_attaches_validated_structured_entries_once() -> None:
    statements = [
        _statement(
            proof="By Lemma 9, the claim follows.",
            references=[
                {
                    "raw": "Lemma 9",
                    "kind": "absolute",
                    "citation": None,
                    "target": "9",
                }
            ],
        )
    ]

    totals = attach_reference_audits_to_statements(statements)

    assert totals["structured_comparable_reference_total"] == 1
    assert totals["exact_match_total"] == 1
    assert (
        statements[0]["reference_audit"]["structured_comparable_reference_total"] == 1
    )
    assert statements[0]["reference_audit"]["exact_match_total"] == 1
    assert [
        identity["signature"]
        for ref in statements[0]["programmatic_references"]
        for identity in ref["comparison_identities"]
    ] == ["statement:lemma|9"]


def test_legacy_composite_policy_remains_reproducible_and_can_exceed_100() -> None:
    assert LEGACY_REFERENCE_AUDIT_POLICY_ID == "legacy-composite-v1"
    score = locator_similarity("1.2.3.4.5.6.7.8.9", "1.2.3.4.5.6.7.8.8")

    assert score["single_segment_numeric_typo"] is True
    assert score["composite"] > 100.0

    refs = [
        {
            "raw": "Lemma 3.21",
            "kind": "absolute",
            "citation": None,
            "target": "3.21",
        }
    ]
    _programmatic, audit = audit_references_for_statement(
        _statement(proof="By Lemma 3.20 we conclude.", references=refs), refs
    )
    assert set(audit) == {
        "structured_comparable_reference_total",
        "programmatic_reference_total",
        "exact_match_total",
        "same_type_wrong_locator_total",
        "same_locator_wrong_type_total",
        "ambiguous_total",
        "structured_only_total",
        "programmatic_only_total",
        "mismatches",
    }
    assert audit["same_type_wrong_locator_total"] == 1


def test_legacy_short_locator_evidence_and_singleton_margin_are_misleading() -> None:
    score = locator_similarity("4", "5")
    assert score["common_prefix_segments"] == 0
    assert score["single_segment_numeric_typo"] is True

    structured = [_relation_entry("structured", "2.4", 0)]
    programmatic = [_relation_entry("programmatic", "2.5", 0)]
    edges = build_locator_candidate_edges(
        structured,
        programmatic,
        ReferenceFuzzyConfig(),
        score_is_eligible=lambda _score: True,
    )
    assert len(edges) == 1
    assert (
        edges[0]["structured_best_alternative_margin"] == edges[0]["score"]["composite"]
    )
    assert (
        edges[0]["programmatic_best_alternative_margin"]
        == edges[0]["score"]["composite"]
    )


def test_v1_builder_preserves_mention_order_that_legacy_locator_sort_loses() -> None:
    refs = [
        {
            "raw": "Theorem 2",
            "kind": "absolute",
            "citation": None,
            "target": "2",
        },
        {
            "raw": "Theorem 10",
            "kind": "absolute",
            "citation": None,
            "target": "10",
        },
    ]

    legacy = to_structured_comparable_entries(refs)
    v1 = to_relation_structured_comparable_entries(refs)

    assert [entry["locator"] for entry in legacy] == ["10", "2"]
    assert [entry["locator"] for entry in v1] == ["2", "10"]
    assert [entry["occurrence_index"] for entry in v1] == [0, 1]


def test_v1_builder_preserves_identity_order_within_one_reference_group() -> None:
    ref = {
        "raw": "Theorems 10 and 2",
        "comparison_identities": [
            _statement_identity("theorem", "10"),
            _statement_identity("theorem", "2"),
        ],
    }

    v1 = to_relation_structured_comparable_entries([ref])

    assert [entry["locator"] for entry in v1] == ["10", "2"]
    assert [entry["occurrence_index"] for entry in v1] == [0, 1]
    assert [entry["raw_locator"] for entry in v1] == ["10", "2"]


def test_v1_exact_duplicate_occurrences_pair_in_source_order() -> None:
    structured = [
        _relation_entry("structured", "2.1", 0),
        _relation_entry("structured", "2.1", 1),
    ]
    programmatic = [
        _relation_entry("programmatic", "2.1", 0),
        _relation_entry("programmatic", "2.1", 1),
    ]

    audit = audit_comparable_reference_entries_v1(structured, programmatic)

    assert audit["policy"]["policy_id"] == RELATION_REFERENCE_AUDIT_POLICY_ID
    assert audit["totals"]["exact_confirmed_total"] == 2
    assert [
        (
            item["structured"]["occurrence_index"],
            item["programmatic"]["occurrence_index"],
        )
        for item in audit["confirmed"]
    ] == [(0, 0), (1, 1)]
    assert len({item["structured"]["entry_id"] for item in audit["confirmed"]}) == 2
    assert audit["structured_only"] == []
    assert audit["programmatic_only"] == []


def test_v1_full_pipeline_retains_duplicate_programmatic_mentions() -> None:
    refs = [
        {"raw": "Lemma 2", "kind": "absolute", "citation": None, "target": "2"},
        {"raw": "Lemma 2", "kind": "absolute", "citation": None, "target": "2"},
    ]
    statement = _statement(
        proof="By Lemma 2 and again Lemma 2 we conclude.",
        references=refs,
    )

    legacy_programmatic, _legacy = audit_references_for_statement(statement, refs)
    programmatic, audit = audit_references_for_statement_v1(
        statement,
        refs,
        statement_position=0,
    )

    assert len(legacy_programmatic) == 1
    assert len(programmatic) == 2
    assert audit["totals"]["exact_confirmed_total"] == 2
    assert [
        item["programmatic"]["occurrence_index"] for item in audit["confirmed"]
    ] == [0, 1]


def test_v1_statement_audit_requires_valid_owning_provenance() -> None:
    with pytest.raises(ValueError, match="statement_position"):
        audit_references_for_statement_v1(
            _statement(),
            [],
            statement_position=-1,
        )


def test_v1_confirms_only_unambiguous_same_locator_wrong_type() -> None:
    audit = audit_comparable_reference_entries_v1(
        [_relation_entry("structured", "2.1", 0, statement_type="definition")],
        [_relation_entry("programmatic", "2.1", 0, statement_type="lemma")],
    )

    assert audit["totals"]["same_locator_wrong_type_confirmed_total"] == 1
    assert audit["confirmed"][0]["relation"] == "same_locator_wrong_type"
    assert audit["confirmed"][0]["confirmation_state"] == "confirmed"

    duplicate_audit = audit_comparable_reference_entries_v1(
        [
            _relation_entry("structured", "2.1", 0, statement_type="definition"),
            _relation_entry("structured", "2.1", 1, statement_type="definition"),
        ],
        [
            _relation_entry("programmatic", "2.1", 0, statement_type="lemma"),
            _relation_entry("programmatic", "2.1", 1, statement_type="lemma"),
        ],
    )
    assert duplicate_audit["confirmed"] == []
    assert {item["disposition"] for item in duplicate_audit["suggestions"]} == {
        "ambiguous"
    }


@pytest.mark.parametrize(
    ("structured_locator", "programmatic_locator", "expected_relation"),
    [
        ("4", "5", "same_parent_terminal_number_changed"),
        ("2.4", "2.5", "same_parent_terminal_number_changed"),
        ("2.4", "2.1.4", "one_segment_inserted_or_removed"),
        ("2.1.4", "2.4", "one_segment_inserted_or_removed"),
        ("a.7", "a.8", "same_parent_terminal_number_changed"),
    ],
)
def test_v1_classifies_segment_relations_without_confirming_them(
    structured_locator: str,
    programmatic_locator: str,
    expected_relation: str,
) -> None:
    audit = audit_comparable_reference_entries_v1(
        [_relation_entry("structured", structured_locator, 0)],
        [_relation_entry("programmatic", programmatic_locator, 0)],
    )
    suggestion = _structured_suggestions(audit)[0]

    assert suggestion["relation"] == expected_relation
    assert suggestion["disposition"] == "suggested"
    assert suggestion["confirmation_state"] == "unconfirmed"
    assert audit["totals"]["structured_one_sided_total"] == 1
    assert audit["totals"]["programmatic_one_sided_total"] == 1
    assert suggestion["entry"]["locator"] == structured_locator
    assert suggestion["partner"]["locator"] == programmatic_locator


def test_v1_short_off_by_one_is_not_typo_or_confirmation() -> None:
    audit = audit_comparable_reference_entries_v1(
        [
            _relation_entry(
                "structured", "4", 0, category="equation", statement_type=None
            )
        ],
        [
            _relation_entry(
                "programmatic", "5", 0, category="equation", statement_type=None
            )
        ],
    )
    suggestion = _structured_suggestions(audit)[0]

    assert suggestion["relation"] == "same_parent_terminal_number_changed"
    assert suggestion["evidence"]["same_parent"] is False
    assert suggestion["evidence"]["parent_segments"] == []
    assert suggestion["evidence"]["off_by_one"] is True
    assert suggestion["evidence"]["semantic_interpretation"] == (
        "nearby_different_locator"
    )
    assert audit["confirmed"] == []


def test_v1_representation_prefix_is_distinct_from_segment_loss() -> None:
    audit = audit_comparable_reference_entries_v1(
        [
            _relation_entry(
                "structured",
                "theorem.3.2",
                0,
                raw_locator="Theorem.3.2",
            )
        ],
        [_relation_entry("programmatic", "3.2", 0)],
    )
    suggestion = _structured_suggestions(audit)[0]

    assert suggestion["relation"] == "representation_prefix_removed"
    assert suggestion["evidence"]["removed_prefix"] == "theorem"
    assert suggestion["evidence"]["surviving_segments"] == ["3", "2"]


def test_v1_shorthand_that_normalizes_to_identity_is_exact() -> None:
    structured = to_relation_structured_comparable_entries(
        [
            {
                "raw": "Theorem (3.2)",
                "kind": "absolute",
                "citation": None,
                "target": "(3.2)",
            }
        ]
    )
    programmatic = [_relation_entry("programmatic", "3.2", 0)]

    audit = audit_comparable_reference_entries_v1(structured, programmatic)

    assert audit["confirmed"][0]["relation"] == "exact_identity"
    assert audit["confirmed"][0]["structured"]["raw_locator"] == "(3.2)"
    assert audit["confirmed"][0]["structured"]["locator"] == "3.2"


def test_v1_shorthand_that_loses_locator_identity_stays_unpaired() -> None:
    structured = [_relation_entry("structured", None, 0)]
    programmatic = [_relation_entry("programmatic", "3.2", 0)]

    audit = audit_comparable_reference_entries_v1(structured, programmatic)
    suggestion = _structured_suggestions(audit)[0]

    assert suggestion["relation"] is None
    assert suggestion["partner"] is None
    assert suggestion["disposition"] == "unpaired"


def test_v1_totals_include_programmatic_only_dispositions_explicitly() -> None:
    audit = audit_comparable_reference_entries_v1(
        [],
        [_relation_entry("programmatic", "3.2", 0)],
    )

    assert audit["totals"]["structured_unpaired_total"] == 0
    assert audit["totals"]["programmatic_unpaired_total"] == 1
    assert audit["totals"]["combined_unpaired_total"] == 1
    assert audit["totals"]["combined_review_queue_total"] == 0


def test_v1_competing_nearby_numbers_expose_reciprocal_metadata_and_alternatives() -> (
    None
):
    audit = audit_comparable_reference_entries_v1(
        [_relation_entry("structured", "3.21", 0)],
        [
            _relation_entry("programmatic", "3.20", 0),
            _relation_entry("programmatic", "3.22", 1),
        ],
    )
    suggestion = _structured_suggestions(audit)[0]

    assert suggestion["disposition"] == "ambiguous"
    assert suggestion["reciprocal_best"] is False
    assert len(suggestion["alternatives"]) == 1
    assert suggestion["partner"]["locator"] == "3.20"
    assert [item["partner"]["locator"] for item in suggestion["alternatives"]] == [
        "3.22"
    ]
    assert all(
        item["partner"]["entry_id"] != suggestion["partner"]["entry_id"]
        for item in suggestion["alternatives"]
    )


def test_v1_rejects_missing_duplicate_or_undeclared_occurrence_provenance() -> None:
    missing = _relation_entry("structured", "2.4", 0)
    del missing["occurrence_index"]
    with pytest.raises(ValueError, match="occurrence_index"):
        audit_comparable_reference_entries_v1(
            [missing],
            [_relation_entry("programmatic", "2.5", 0)],
        )

    undeclared = _relation_entry("structured", "2.4", 0)
    undeclared["statement_position"] = 0  # type: ignore[typeddict-unknown-key]
    with pytest.raises(ValueError, match="undeclared fields"):
        audit_comparable_reference_entries_v1(
            [undeclared],
            [_relation_entry("programmatic", "2.5", 0)],
        )

    with pytest.raises(ValueError, match="duplicates occurrence provenance"):
        audit_comparable_reference_entries_v1(
            [
                _relation_entry("structured", "2.4", 0),
                _relation_entry("structured", "2.6", 0),
            ],
            [_relation_entry("programmatic", "2.5", 0)],
        )


def test_v1_single_candidate_has_no_fabricated_margin_confidence() -> None:
    audit = audit_comparable_reference_entries_v1(
        [_relation_entry("structured", "2.4", 0)],
        [_relation_entry("programmatic", "2.5", 0)],
    )
    suggestion = _structured_suggestions(audit)[0]

    assert suggestion["reciprocal_best"] is True
    assert suggestion["order_supported"] is True
    assert "margin" not in suggestion
    assert suggestion["alternatives"] == []


def test_v1_uses_mention_order_not_lexicographic_locator_order() -> None:
    structured = [
        _relation_entry("structured", "10", 0),
        _relation_entry("structured", "2", 1),
    ]
    programmatic = [
        _relation_entry("programmatic", "10", 0),
        _relation_entry("programmatic", "2", 1),
    ]

    audit = audit_comparable_reference_entries_v1(structured, programmatic)

    assert [item["structured"]["locator"] for item in audit["confirmed"]] == [
        "10",
        "2",
    ]


def test_v1_marks_crossing_alternative_as_not_order_supported() -> None:
    audit = audit_comparable_reference_entries_v1(
        [
            _relation_entry("structured", "1.1", 0),
            _relation_entry("structured", "2.1", 1),
        ],
        [
            _relation_entry("programmatic", "2.2", 0),
            _relation_entry("programmatic", "1.2", 1),
        ],
    )
    candidates = [
        candidate
        for record in _structured_suggestions(audit)
        for candidate in [record, *record["alternatives"]]
    ]

    assert sum(item["order_supported"] is True for item in candidates) == 1
    assert sum(item["order_supported"] is False for item in candidates) == 1


@pytest.mark.parametrize(
    ("category", "statement_type", "citation_items", "expected_relation"),
    [
        ("statement", "lemma", None, "same_parent_terminal_number_changed"),
        (
            "semantic_locator",
            "theorem",
            ["Fixture11"],
            "same_parent_terminal_number_changed",
        ),
        ("equation", None, None, "same_parent_terminal_number_changed"),
        ("unknown", None, None, None),
    ],
)
def test_v1_partitions_named_relations_by_reference_category(
    category: str,
    statement_type: str | None,
    citation_items: list[str] | None,
    expected_relation: str | None,
) -> None:
    audit = audit_comparable_reference_entries_v1(
        [
            _relation_entry(
                "structured",
                "2.4",
                0,
                category=category,
                statement_type=statement_type,
                citation_items=citation_items,
            )
        ],
        [
            _relation_entry(
                "programmatic",
                "2.5",
                0,
                category=category,
                statement_type=statement_type,
                citation_items=citation_items,
            )
        ],
    )
    suggestion = _structured_suggestions(audit)[0]

    assert suggestion["relation"] == expected_relation
    assert suggestion["disposition"] == (
        "suggested" if expected_relation is not None else "unpaired"
    )


def test_v1_semantic_locator_requires_equal_citation_partition() -> None:
    audit = audit_comparable_reference_entries_v1(
        [
            _relation_entry(
                "structured",
                "3.21",
                0,
                category="semantic_locator",
                citation_items=["Other24"],
            )
        ],
        [
            _relation_entry(
                "programmatic",
                "3.20",
                0,
                category="semantic_locator",
                citation_items=["Fixture11"],
            )
        ],
    )

    assert _structured_suggestions(audit)[0]["disposition"] == "unpaired"


def test_v1_never_proposes_across_reference_categories() -> None:
    audit = audit_comparable_reference_entries_v1(
        [_relation_entry("structured", "4", 0, statement_type="theorem")],
        [
            _relation_entry(
                "programmatic", "5", 0, category="equation", statement_type=None
            )
        ],
    )

    assert _structured_suggestions(audit)[0]["disposition"] == "unpaired"


def test_v1_is_stable_under_construction_order_permutations_with_positions() -> None:
    structured = [
        _relation_entry("structured", "1.1", 0),
        _relation_entry("structured", "2.1", 1),
    ]
    programmatic = [
        _relation_entry("programmatic", "1.2", 0),
        _relation_entry("programmatic", "2.2", 1),
    ]

    forward = audit_comparable_reference_entries_v1(structured, programmatic)
    permuted = audit_comparable_reference_entries_v1(
        list(reversed(structured)), list(reversed(programmatic))
    )

    assert forward == permuted


def test_reference_audit_rejects_direct_structured_refs_without_identity() -> None:
    with pytest.raises(
        ValueError,
        match=r"structured_refs\[0\] must carry a valid structured reference identity",
    ):
        audit_references_for_statement(_statement(), [{"raw": "not projectable"}])


def test_attach_reference_audits_treats_absent_references_as_empty() -> None:
    statement = _statement(proof="No reference.")
    del statement["references"]

    totals = attach_reference_audits_to_statements([statement])

    assert totals["structured_comparable_reference_total"] == 0
    assert statement["reference_audit"]["structured_comparable_reference_total"] == 0
