from __future__ import annotations

from doc_processing.references.identity import (
    absolute_reference_identity,
    comparable_reference_identities,
    equation_identities,
    parsed_statement_identity,
    reference_identity_to_dict,
    semantic_locator_identity,
    semantic_locator_parts,
)
from doc_processing.references.signatures import reference_signatures_from_payload


def test_parsed_statement_identity_prefers_structured_fields() -> None:
    ref = {
        "raw": "Theorem 9.9",
        "_parsed_type": "Lemma",
        "_parsed_label": "2.1(a)",
    }

    assert parsed_statement_identity(ref) == ("lemma", "2.1")


def test_parsed_statement_identity_falls_back_to_raw() -> None:
    ref = {"raw": "By Corollary 3.4 we are done."}

    assert parsed_statement_identity(ref) == ("corollary", "3.4")


def test_absolute_reference_identity_normalizes_target_separately() -> None:
    ref = {"raw": "Lemma 3.1", "target": "(4.2)"}

    identity = absolute_reference_identity(ref)

    assert identity.statement_type == "lemma"
    assert identity.parsed_label == "3.1"
    assert identity.target_label == "4.2"


def test_semantic_locator_identity_requires_citation_items() -> None:
    ref = {
        "citation_statement_type": "Thm.",
        "citation_statement_number": "1.6",
        "citation_items": ["Synth11", " Other24 ", "Synth11"],
    }

    identity = semantic_locator_identity(ref)

    assert semantic_locator_parts(ref) == ("theorem", "1.6")
    assert identity is not None
    assert reference_identity_to_dict(identity) == {
        "category": "semantic_locator",
        "signature": "semantic_locator:theorem|1.6|Other24,Synth11",
        "statement_type": "theorem",
        "locator": "1.6",
        "citation_items": ["Other24", "Fixture11"],
    }


def test_equation_identities_normalize_equation_labels() -> None:
    identities = equation_identities({"equation_labels": ["(2.1)", "A.3"]})

    assert [identity.signature for identity in identities] == [
        "equation:2.1",
        "equation:a.3",
    ]


def test_empty_or_malformed_reference_has_no_identity() -> None:
    assert parsed_statement_identity({"raw": "not a numbered statement"}) is None
    assert semantic_locator_identity({"citation_statement_type": "theorem"}) is None
    assert equation_identities({"equation_labels": "2.1"}) == []
    assert comparable_reference_identities({"raw": "not a reference"}) == []


def test_comparable_reference_identities_expand_grouped_references() -> None:
    identities = comparable_reference_identities(
        {
            "raw": "Assumptions 1-3 and Theorems 2.1 and 2.2",
            "kind": "absolute",
        }
    )

    assert sorted(identity.signature for identity in identities) == [
        "statement:assumption|1",
        "statement:assumption|2",
        "statement:assumption|3",
        "statement:theorem|2.1",
        "statement:theorem|2.2",
    ]


def test_reference_signatures_from_payload_builds_canonical_verifier_signature() -> (
    None
):
    signatures = reference_signatures_from_payload(
        {"raw": r"\eqref{eq:main}", "kind": "absolute"}
    )

    assert [signature.to_dict() for signature in signatures] == [
        {
            "category": "target_equation",
            "key": "label:eq:main",
            "kind": "absolute",
        }
    ]
