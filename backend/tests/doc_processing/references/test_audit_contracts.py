from __future__ import annotations

from doc_processing.references.comparable_entries import (
    build_mismatch_record,
    to_comparable_entries,
    to_programmatic_reference_identities,
)
from doc_processing.references.semantic_extraction import (
    extract_programmatic_references,
)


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
