from __future__ import annotations

import json
from typing import Any

import pytest

from doc_processing.references.audit import audit_references_for_statement
from doc_processing.references.comparable_entries import (
    build_mismatch_record,
    to_comparable_entries,
    to_programmatic_comparable_entries,
    to_programmatic_reference_identities,
    validate_programmatic_reference_payload,
)
from doc_processing.references.semantic_extraction import (
    extract_programmatic_references,
)
from doc_processing.references.resolver import (
    build_equation_statement_registry,
    build_statement_registry,
    load_flattened_statements,
    resolve_references,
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
    assert programmatic_refs == [
        {
            "raw": "[Theorem 2.1, AB16]",
            "kind": "semantic",
            "citation": "[Theorem 2.1, AB16]",
            "target": None,
            "source_field": "statement",
            "parsed_statement_type": "theorem",
            "parsed_statement_number": "2.1",
            "_citation_item": "AB16",
            "citation_items": ["AB16"],
            "citation_locator": "2.1",
            "citation_reference": True,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "comparison_identities": [
                {
                    "category": "semantic_locator",
                    "signature": "semantic_locator:theorem|2.1|AB16",
                    "statement_type": "theorem",
                    "locator": "2.1",
                    "citation_items": ["AB16"],
                }
            ],
        }
    ]


def test_malformed_comparison_identity_fails_at_comparable_boundary() -> None:
    with pytest.raises(ValueError, match="signature"):
        to_comparable_entries(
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
            ],
            origin="programmatic",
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
            "comparison_identities": [
                {
                    "category": "statement",
                    "signature": "statement:lemma|2.1",
                    "statement_type": "lemma",
                    "locator": "2.1",
                }
            ],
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
        "comparison_identities": [
            {
                "category": "statement",
                "signature": "statement:lemma|2.1",
                "statement_type": "lemma",
                "locator": "2.1",
            }
        ],
    }


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("_confidence_tier", 2, "_confidence_tier"),
        ("_command", 2, "_command"),
        ("_ref_label", 2, "_ref_label"),
        ("_textual_absolute", "yes", "_textual_absolute"),
        ("_citation_item", 2, "_citation_item"),
        ("_citation_items", ["AB16", 2], "_citation_items"),
        ("citation_items", [1], "citation_items"),
        ("citation_locator", 2, "citation_locator"),
        ("citation_statement_name", 2, "citation_statement_name"),
        ("citation_reference", "true", "citation_reference"),
        ("_equation_labels", ["E1", 2], "_equation_labels"),
        ("equation_labels", ["E1", 2], "equation_labels"),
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


def test_resolver_enrichment_preserves_validated_flattened_statement_fields(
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
                ],
            }
        ),
        encoding="utf-8",
    )

    statements, *_ = load_flattened_statements([part_file])
    result = resolve_references(
        statements,
        build_statement_registry(statements),
        build_equation_statement_registry(statements),
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )

    statement = statements[0]
    assert result.stats["references_total"] == 1
    assert statement["type"] == "Theorem"
    assert statement["author_label"] == "1"
    assert statement["system_number"] == "1"
    assert statement["inferred"] is False
    assert statement["statement"].startswith("Theorem 1")
    assert statement["proof"] is None
    assert statement["equations"] == ["1.1"]
    assert statement["index"] == 0
    assert statement["part_file"] == "paper_part_001.json"
    assert statement["part_statement_index"] == 0
    assert "programmatic_references" in statement
    assert "reference_audit" in statement
    assert "used_by" in statement
