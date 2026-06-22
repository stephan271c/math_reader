from __future__ import annotations

from doc_processing.references.identity import (
    AbsoluteReferenceIdentity,
    ReferenceIdentity,
)
from doc_processing.references.signatures import ReferenceSignature


def test_absolute_reference_from_parsed_payload_prefers_structured_fields() -> None:
    ref = {
        "raw": "Theorem 9.9",
        "_parsed_type": "Lemma",
        "_parsed_label": "2.1(a)",
    }

    identity = AbsoluteReferenceIdentity.from_parsed_payload(ref)

    assert identity is not None
    assert identity.statement_type == "lemma"
    assert identity.parsed_label == "2.1"


def test_absolute_reference_from_parsed_payload_falls_back_to_raw() -> None:
    ref = {"raw": "By Corollary 3.4 we are done."}

    identity = AbsoluteReferenceIdentity.from_parsed_payload(ref)

    assert identity is not None
    assert identity.statement_type == "corollary"
    assert identity.parsed_label == "3.4"


def test_absolute_reference_payload_normalizes_target_separately() -> None:
    ref = {"raw": "Lemma 3.1", "target": "(4.2)"}

    identity = AbsoluteReferenceIdentity.from_reference_payload(ref)

    assert identity.statement_type == "lemma"
    assert identity.parsed_label == "3.1"
    assert identity.target_label == "4.2"


def test_semantic_locator_payload_identity_requires_citation_items() -> None:
    ref = {
        "citation_statement_type": "Thm.",
        "citation_statement_number": "1.6",
        "citation_items": ["Synth11", " Other24 ", "Synth11"],
    }

    identity = ReferenceIdentity.semantic_locator_from_payload(ref)

    assert ReferenceIdentity.has_semantic_locator_payload(ref)
    assert identity is not None
    assert identity.to_dict() == {
        "category": "semantic_locator",
        "signature": "semantic_locator:theorem|1.6|Other24,Synth11",
        "statement_type": "theorem",
        "locator": "1.6",
        "citation_items": ["Other24", "Synth11"],
    }


def test_equation_payload_identities_normalize_equation_labels() -> None:
    identities = ReferenceIdentity.equations_from_payload(
        {"equation_labels": ["(2.1)", "A.3"]}
    )

    assert [identity.signature for identity in identities] == [
        "equation:2.1",
        "equation:a.3",
    ]


def test_empty_or_malformed_reference_has_no_identity() -> None:
    assert (
        AbsoluteReferenceIdentity.from_parsed_payload(
            {"raw": "not a numbered statement"}
        )
        is None
    )
    assert (
        ReferenceIdentity.semantic_locator_from_payload(
            {"citation_statement_type": "theorem"}
        )
        is None
    )
    assert ReferenceIdentity.equations_from_payload({"equation_labels": "2.1"}) == []


def test_reference_signature_payload_builds_canonical_verifier_signature() -> None:
    signatures = ReferenceSignature.from_reference_payload(
        {"raw": r"\eqref{eq:main}", "kind": "absolute"}
    )

    assert [signature.to_dict() for signature in signatures] == [
        {
            "category": "target_equation",
            "key": "label:eq:main",
            "kind": "absolute",
        }
    ]
