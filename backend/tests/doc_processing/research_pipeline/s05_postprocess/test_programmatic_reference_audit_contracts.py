from __future__ import annotations

from typing import Any

import pytest

from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit import (
    audit as audit_module,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.audit import (
    attach_reference_audits_to_statements,
    audit_references_for_statement,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.comparable_entries import (
    ProgrammaticReferencePayload,
    build_mismatch_record,
    structured_comparable_entries_from_validations,
    to_identity_comparable_entries,
    to_programmatic_comparable_entries,
    to_programmatic_reference_identities,
    to_structured_comparable_entries,
    validate_programmatic_reference_payload,
    validate_structured_reference_for_audit,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.locator_matching import (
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


def _semantic_locator_identity(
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
        _statement(proof="By Glim counting theorem [Fixture11, 3.6] we conclude.")
    )

    assert len(refs) == 1
    ref = refs[0]
    assert ref["raw"] == "Glim counting theorem [Fixture11, 3.6]"
    assert ref["source_field"] == "proof"
    assert ref["citation_items"] == ["Fixture11"]
    assert ref["comparison_identities"] == [
        _semantic_locator_identity("theorem", "3.6", ["Fixture11"])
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
        _semantic_locator_identity("theorem", "6", ["15"])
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
        _semantic_locator_identity("theorem", "2.1", ["AB16"])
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
    exact_refs = [{"raw": "Lemma 1", "kind": "absolute", "target": "1"}]
    _programmatic_refs, exact = audit_references_for_statement(
        _statement(proof="By Lemma 1 we conclude.", references=exact_refs),
        exact_refs,
    )

    wrong_locator_refs = [{"raw": "Lemma 3.21", "kind": "absolute", "target": "3.21"}]
    _programmatic_refs, wrong_locator = audit_references_for_statement(
        _statement(
            proof="By Lemma 3.20 we conclude.",
            references=wrong_locator_refs,
        ),
        wrong_locator_refs,
    )

    wrong_type_refs = [{"raw": "Definition 2.1", "kind": "absolute", "target": "2.1"}]
    _programmatic_refs, wrong_type = audit_references_for_statement(
        _statement(proof="By Lemma 2.1 we conclude.", references=wrong_type_refs),
        wrong_type_refs,
    )

    structured_only_refs = [{"raw": "Theorem 8", "kind": "absolute", "target": "8"}]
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
            references=[{"raw": "Lemma 1", "kind": "absolute", "target": "1"}],
        ),
        _statement(
            proof="By Lemma 3.20 we conclude.",
            references=[{"raw": "Lemma 3.21", "kind": "absolute", "target": "3.21"}],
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
        {},
        {"raw": "   ", "kind": "absolute", "target": None},
        {"raw": "not a reference", "kind": "absolute", "target": None},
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


def test_attach_reference_audits_rejects_malformed_present_structured_field() -> None:
    statements = [
        _statement(
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": 3,
                    "target": "1",
                }
            ]
        )
    ]

    with pytest.raises(ValueError, match="kind must be a string"):
        attach_reference_audits_to_statements(statements)


def test_structured_reference_audit_rejects_unsupported_reference_root_key() -> None:
    with pytest.raises(
        ValueError,
        match=r"structured_refs\[0\] has unsupported reference key\(s\): "
        r"\['unexpected'\]",
    ):
        audit_references_for_statement(
            _statement(),
            [{"raw": "Lemma 1", "unexpected": object()}],
        )


def test_structured_reference_audit_rejects_malformed_nested_resolver_fields() -> None:
    with pytest.raises(
        ValueError,
        match=r"structured_refs\[0\] candidate_resolutions\[0\] "
        "index must be an integer",
    ):
        audit_references_for_statement(
            _statement(),
            [{"raw": "Lemma 1", "candidate_resolutions": [{"index": True}]}],
        )

    with pytest.raises(
        ValueError,
        match=r"structured_refs\[0\] equation_link status must be a string",
    ):
        audit_references_for_statement(
            _statement(),
            [{"raw": "Lemma 1", "equation_link": {"status": 3}}],
        )


def test_structured_reference_audit_validator_returns_comparable_entries() -> None:
    validation = validate_structured_reference_for_audit(
        {"raw": "Lemma 2.1", "kind": "absolute", "target": "2.1"},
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


def test_attach_reference_audits_uses_validated_structured_entries_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statements = [
        _statement(
            proof="By Lemma 9, the claim follows.",
            references=[{"raw": "not projectable"}],
        )
    ]
    calls = 0

    def fake_validate(
        refs: list[dict[str, Any]],
        *,
        context: str,
    ) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        assert context == "statement[0].references"
        assert refs == statements[0]["references"]
        return [
            {
                "reference": dict(refs[0]),
                "state": "comparable",
                "comparable_entries": [
                    {
                        "origin": "structured",
                        "raw": "Lemma 9",
                        "category": "statement",
                        "signature": "statement:lemma|9",
                        "normalized_identity": "lemma|9",
                        "statement_type": "lemma",
                        "locator": "9",
                    }
                ],
            }
        ]

    monkeypatch.setattr(
        audit_module,
        "validate_structured_references_for_audit",
        fake_validate,
    )

    totals = audit_module.attach_reference_audits_to_statements(statements)

    assert calls == 1
    assert totals["structured_comparable_reference_total"] == 1
    assert totals["exact_match_total"] == 1


def test_reference_audit_rejects_direct_structured_refs_without_identity() -> None:
    with pytest.raises(
        ValueError,
        match=r"structured_refs\[0\] must carry a valid structured reference identity",
    ):
        audit_references_for_statement(_statement(), [{}])


def test_attach_reference_audits_treats_absent_references_as_empty() -> None:
    statement = _statement(proof="No reference.")
    del statement["references"]

    totals = attach_reference_audits_to_statements([statement])

    assert totals["structured_comparable_reference_total"] == 0
    assert statement["reference_audit"]["structured_comparable_reference_total"] == 0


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
        {"raw": "Theorem 3.21", "kind": "absolute", "target": "3.21"},
        {"raw": "Theorem 5.20", "kind": "absolute", "target": "5.20"},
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
            proof="By Glim counting theorem [Fixture11, 3.20] we conclude.",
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
            "target": None,
            "equation_labels": ["3.21"],
            "equation_reference": True,
        },
        {
            "raw": "(5.20)",
            "kind": "absolute",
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
            "target": "4.1",
        },
        {"raw": "Remark 4.2", "kind": "absolute", "target": "4.2"},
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
            "target": "4.1",
        },
        {"raw": "Remark 3.21", "kind": "absolute", "target": "3.21"},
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


def test_programmatic_comparable_entries_derive_missing_identities() -> None:
    programmatic_refs: list[ProgrammaticReferencePayload] = [
        {
            "raw": "Lemma 2.1",
            "kind": "absolute",
            "citation": None,
            "target": "2.1",
            "source_field": "statement",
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
    assert "comparison_identities" not in programmatic_refs[0]


def test_malformed_comparison_identity_fails_at_comparable_boundary() -> None:
    with pytest.raises(ValueError, match="signature"):
        to_programmatic_comparable_entries(
            [
                {
                    "raw": "Lemma 2.1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "2.1",
                    "source_field": "statement",
                    "comparison_identities": [
                        {
                            "category": "statement",
                            "signature": 12,
                        }
                    ],
                }
            ]
        )


def test_unknown_identity_category_fails_at_comparable_boundary() -> None:
    with pytest.raises(ValueError, match="category"):
        to_programmatic_comparable_entries(
            [
                {
                    "raw": "Bogus",
                    "kind": "absolute",
                    "citation": None,
                    "target": None,
                    "source_field": "statement",
                    "comparison_identities": [
                        {"category": "bogus", "signature": "bogus:x"},
                    ],
                }
            ]
        )


def test_identity_category_signature_mismatch_fails_at_comparable_boundary() -> None:
    with pytest.raises(ValueError, match="signature"):
        to_programmatic_comparable_entries(
            [
                {
                    "raw": "Lemma 2.1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "2.1",
                    "source_field": "statement",
                    "comparison_identities": [
                        {
                            "category": "statement",
                            "signature": "equation:eq1",
                            "statement_type": "lemma",
                            "locator": "2.1",
                        },
                    ],
                }
            ]
        )


@pytest.mark.parametrize(
    ("identity", "message"),
    [
        (
            {
                "category": "statement",
                "signature": "statement:lemma|2.1",
                "locator": "2.1",
            },
            "statement_type",
        ),
        (
            {
                "category": "statement",
                "signature": "statement:lemma|2.1",
                "statement_type": "   ",
                "locator": "2.1",
            },
            "statement_type",
        ),
        (
            {
                "category": "equation",
                "signature": "equation:eq1",
            },
            "locator",
        ),
        (
            {
                "category": "equation",
                "signature": "equation:eq1",
                "locator": "eq1",
                "statement_type": "lemma",
            },
            "statement_type",
        ),
        (
            {
                "category": "semantic_locator",
                "signature": "semantic_locator:theorem|2.1|AB16",
                "statement_type": "theorem",
                "locator": "2.1",
            },
            "citation_items",
        ),
        (
            {
                "category": "semantic_locator",
                "signature": "semantic_locator:theorem|2.1|AB16",
                "statement_type": "theorem",
                "locator": "2.1",
                "citation_items": [],
            },
            "citation_items",
        ),
        (
            {
                "category": "semantic_locator",
                "signature": "semantic_locator:theorem|2.1|AB16",
                "statement_type": "theorem",
                "locator": "2.1",
                "citation_items": ["AB16", "   "],
            },
            "citation_items",
        ),
    ],
)
def test_identity_category_required_fields_are_enforced(
    identity: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        to_programmatic_comparable_entries(
            [
                {
                    "raw": "Reference",
                    "kind": "absolute",
                    "citation": None,
                    "target": None,
                    "source_field": "statement",
                    "comparison_identities": [identity],
                }
            ]
        )


def test_identity_comparable_entries_validate_exported_carrier_payloads() -> None:
    with pytest.raises(ValueError, match="category"):
        to_identity_comparable_entries(
            [
                {
                    "raw": "Bogus",
                    "source_field": "statement",
                    "comparison_identities": [
                        {"category": "bogus", "signature": "bogus:x"},
                    ],
                }
            ],
            origin="programmatic",
        )


def test_none_comparison_identities_fail_at_comparable_boundary() -> None:
    with pytest.raises(ValueError, match="comparison_identities must be a list"):
        to_programmatic_comparable_entries(
            [
                {
                    "raw": "Lemma 2.1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "2.1",
                    "source_field": "statement",
                    "comparison_identities": None,
                }
            ]
        )


def test_programmatic_reference_payload_validator_projects_clean_typed_payload() -> (
    None
):
    payload = validate_programmatic_reference_payload(
        {
            "raw": "Lemma 2.1",
            "kind": "absolute",
            "citation": None,
            "target": "2.1",
            "source_field": "statement",
            "_confidence_tier": "explicit",
            "_command": "ref",
            "_ref_label": "thm:main",
            "_textual_absolute": True,
            "_citation_item": "AB16",
            "_citation_items": ["AB16", "CD17"],
            "citation_items": ["2.1"],
            "citation_locator": "2.1",
            "citation_statement_name": "Smith theorem",
            "citation_reference": True,
            "equation_labels": ["E1"],
            "_equation_labels": ["eq:main"],
            "equation_reference": False,
            "comparison_identities": [_statement_identity("lemma", "2.1")],
            "unexpected_internal": object(),
        },
        context="programmatic reference 0",
    )

    assert payload == {
        "raw": "Lemma 2.1",
        "kind": "absolute",
        "citation": None,
        "target": "2.1",
        "source_field": "statement",
        "_confidence_tier": "explicit",
        "_command": "ref",
        "_ref_label": "thm:main",
        "_textual_absolute": True,
        "_citation_item": "AB16",
        "_citation_items": ["AB16", "CD17"],
        "citation_items": ["2.1"],
        "citation_locator": "2.1",
        "citation_statement_name": "Smith theorem",
        "citation_reference": True,
        "equation_labels": ["E1"],
        "_equation_labels": ["eq:main"],
        "equation_reference": False,
        "comparison_identities": [_statement_identity("lemma", "2.1")],
    }


def test_programmatic_reference_payload_validator_accepts_relative_kind() -> None:
    assert validate_programmatic_reference_payload(
        {
            "raw": "above",
            "kind": "relative",
            "citation": None,
            "target": None,
            "source_field": "proof",
        },
        context="programmatic reference 0",
    ) == {
        "raw": "above",
        "kind": "relative",
        "citation": None,
        "target": None,
        "source_field": "proof",
    }


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("kind", "citation", "kind"),
        ("source_field", "title", "source_field"),
    ],
)
def test_programmatic_reference_payload_kind_and_source_field_are_narrow(
    field_name: str,
    value: object,
    message: str,
) -> None:
    ref: dict[str, Any] = {
        "raw": "Lemma 2.1",
        "kind": "absolute",
        "citation": None,
        "target": "2.1",
        "source_field": "statement",
        field_name: value,
    }

    with pytest.raises(ValueError, match=message):
        validate_programmatic_reference_payload(
            ref,
            context="programmatic reference 0",
        )


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("_confidence_tier", 2, "_confidence_tier"),
        ("_command", 2, "_command"),
        ("_ref_label", 2, "_ref_label"),
        ("_textual_absolute", "yes", "_textual_absolute"),
        ("_citation_item", 2, "_citation_item"),
        ("_citation_item", "   ", "_citation_item"),
        ("_citation_items", ["AB16", 2], "_citation_items"),
        ("_citation_items", ["AB16", "   "], "_citation_items"),
        ("citation_items", [1], "citation_items"),
        ("citation_items", ["AB16", ""], "citation_items"),
        ("citation_locator", 2, "citation_locator"),
        ("citation_statement_name", 2, "citation_statement_name"),
        ("citation_reference", "true", "citation_reference"),
        ("_equation_labels", ["E1", 2], "_equation_labels"),
        ("_equation_labels", ["eq:main", "   "], "_equation_labels"),
        ("equation_labels", ["E1", 2], "equation_labels"),
        ("equation_labels", [""], "equation_labels"),
        ("equation_reference", "false", "equation_reference"),
    ],
)
def test_programmatic_reference_payload_validator_rejects_malformed_optional_fields(
    field_name: str,
    value: object,
    message: str,
) -> None:
    ref: dict[str, Any] = {
        "raw": "Lemma 2.1",
        "kind": "absolute",
        "citation": None,
        "target": "2.1",
        "source_field": "statement",
        field_name: value,
    }

    with pytest.raises(ValueError, match=message):
        validate_programmatic_reference_payload(
            ref,
            context="programmatic reference 0",
        )
