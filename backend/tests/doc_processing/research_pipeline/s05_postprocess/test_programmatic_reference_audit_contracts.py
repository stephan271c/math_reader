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
    build_mismatch_record,
    structured_comparable_entries_from_validations,
    to_programmatic_comparable_entries,
    to_programmatic_reference_identities,
    to_structured_comparable_entries,
    validate_structured_reference_for_audit,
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


def test_structured_reference_audit_preserves_unread_reference_provenance() -> None:
    validation = validate_structured_reference_for_audit(
        {"raw": "Lemma 1", "unexpected": {"audit": "metadata"}},
        context="structured_refs[0]",
    )

    assert validation["state"] == "comparable"
    assert validation["reference"]["unexpected"] == {"audit": "metadata"}


def test_structured_reference_audit_preserves_nested_resolver_provenance() -> None:
    validation = validate_structured_reference_for_audit(
        {
            "raw": r"\ref{missing}",
            "kind": "absolute",
            "citation": None,
            "target": None,
            "target_collection": None,
            "target_index": None,
            "resolution_status": "unlinked",
            "candidate_resolutions": [{"index": True}],
            "equation_link": {"status": 3},
        },
        context="structured_refs[0]",
    )

    assert validation["state"] == "unlinked"
    assert validation["reference"]["candidate_resolutions"] == [{"index": True}]
    assert validation["reference"]["equation_link"] == {"status": 3}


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
        audit_references_for_statement(_statement(), [{"raw": "not projectable"}])


def test_attach_reference_audits_treats_absent_references_as_empty() -> None:
    statement = _statement(proof="No reference.")
    del statement["references"]

    totals = attach_reference_audits_to_statements([statement])

    assert totals["structured_comparable_reference_total"] == 0
    assert statement["reference_audit"]["structured_comparable_reference_total"] == 0
