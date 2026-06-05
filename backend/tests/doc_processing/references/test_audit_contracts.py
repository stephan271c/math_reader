from __future__ import annotations

import json
from typing import Any

import pytest

from doc_processing.references.audit import audit_references_for_statement
from doc_processing.references.comparable_entries import (
    build_mismatch_record,
    to_comparable_entries,
    to_programmatic_reference_identities,
)
from doc_processing.references.semantic_extraction import (
    extract_programmatic_references,
)
from doc_processing.references.resolver import load_flattened_statements


def test_public_comparable_helpers_emit_legacy_shapes() -> None:
    ref = {"raw": "Lemma 2.1", "kind": "absolute", "citation": None, "target": "2.1"}

    identities = to_programmatic_reference_identities(ref)
    assert identities == [
        {
            "category": "statement",
            "signature": "statement:lemma|2.1",
            "statement_type": "lemma",
            "locator": "2.1",
        }
    ]

    entries = to_comparable_entries([ref], origin="structured")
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
    assert refs[0]["comparison_identities"] == [
        {
            "category": "statement",
            "signature": "statement:lemma|2.1",
            "statement_type": "lemma",
            "locator": "2.1",
        }
    ]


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
        {
            "category": "statement",
            "signature": "statement:lemma|2.1",
            "statement_type": "lemma",
            "locator": "2.1",
        }
    ]
    assert isinstance(programmatic_ref["_textual_absolute"], bool)
    assert isinstance(programmatic_ref["_confidence_tier"], str)


def test_resolver_loading_rejects_invalid_normalized_extraction_artifact(
    tmp_path,
) -> None:
    part_file = tmp_path / "paper_part_001.json"
    part_file.write_text(
        json.dumps(
            {
                "source_file": "paper.md",
                "response": [
                    {
                        "type": "Theorem",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": "Theorem 1. Missing inferred.",
                        "proof": None,
                        "equations": [],
                        "references": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="inferred"):
        load_flattened_statements([part_file])
