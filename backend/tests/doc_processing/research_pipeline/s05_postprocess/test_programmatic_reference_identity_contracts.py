from __future__ import annotations

from typing import Any

import pytest

from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.comparable_entries import (
    ProgrammaticReferencePayload,
    to_identity_comparable_entries,
    to_programmatic_comparable_entries,
    validate_programmatic_reference_payload,
)


def _statement_identity(statement_type: str, locator: str) -> dict[str, Any]:
    return {
        "category": "statement",
        "signature": f"statement:{statement_type}|{locator}",
        "statement_type": statement_type,
        "locator": locator,
    }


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
