from __future__ import annotations

import pytest

from doc_processing.references.identity import (
    AbsoluteReferenceIdentity,
    ReferenceIdentity,
    StructuredTargetIdentity,
)
from doc_processing.references.signatures import (
    ReferenceSignature,
    equation_display_labels,
)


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


def test_structured_target_identity_round_trips_remapped_provenance() -> None:
    payload = {
        "namespace": "chunk_system_number",
        "source_part": "paper_part_002.json",
        "source_statement_index": 4,
        "source_system_number": "2.3",
        "status": "resolved",
        "statement_index": 17,
    }

    identity = StructuredTargetIdentity.from_reference_payload(
        {"target_identity": payload}
    )

    assert identity is not None
    assert identity.to_dict() == payload


def test_structured_target_identity_rejects_unqualified_final_index() -> None:
    with pytest.raises(ValueError, match="namespace must be 'chunk_system_number'"):
        StructuredTargetIdentity.from_reference_payload(
            {
                "target_identity": {
                    "namespace": "system_number",
                    "source_part": "part.json",
                    "source_statement_index": 0,
                    "source_system_number": "1",
                    "status": "resolved",
                    "statement_index": 2,
                }
            }
        )


def test_semantic_locator_payload_identity_requires_citation_items() -> None:
    ref = {
        "citation_statement_type": "Thm.",
        "citation_statement_number": "1.6",
        "citation_items": ["Synth11", " Other24 ", "Synth11"],
    }

    identity = ReferenceIdentity.semantic_locator_from_payload(ref)

    assert identity is not None
    assert identity.to_dict() == {
        "category": "semantic_locator",
        "signature": "semantic_locator:theorem|1.6|Other24,Synth11",
        "statement_type": "theorem",
        "locator": "1.6",
        "citation_items": ["Other24", "Synth11"],
    }


def test_semantic_locator_constructor_canonicalizes_citation_items() -> None:
    identity = ReferenceIdentity.semantic_locator(
        statement_type="theorem",
        locator="1.6",
        citation_items=["Synth11", " Other24 ", "Synth11"],
    )

    assert identity.to_dict() == {
        "category": "semantic_locator",
        "signature": "semantic_locator:theorem|1.6|Other24,Synth11",
        "statement_type": "theorem",
        "locator": "1.6",
        "citation_items": ["Other24", "Synth11"],
    }


def test_semantic_locator_constructor_rejects_empty_citation_items() -> None:
    with pytest.raises(
        ValueError,
        match="semantic locator identity requires at least one citation item",
    ):
        ReferenceIdentity.semantic_locator(
            statement_type="theorem",
            locator="1.6",
            citation_items=[" ", ""],
        )


def test_semantic_locator_from_payload_drops_blank_citation_items() -> None:
    assert (
        ReferenceIdentity.semantic_locator_from_payload(
            {
                "citation_statement_type": "Theorem",
                "citation_statement_number": "1.6",
                "citation_items": [" ", ""],
            }
        )
        is None
    )


def test_semantic_locator_identity_payload_requires_canonical_signature() -> None:
    with pytest.raises(
        ValueError,
        match=(
            "identity signature must match canonical identity "
            "'semantic_locator:theorem|1.6|Other24,Synth11'"
        ),
    ):
        ReferenceIdentity.from_payload(
            {
                "category": "semantic_locator",
                "signature": "semantic_locator:theorem|1.6|Synth11,Other24",
                "statement_type": "theorem",
                "locator": "1.6",
                "citation_items": ["Synth11", "Other24"],
            },
            context="identity",
        )


def test_equation_payload_identities_normalize_equation_labels() -> None:
    identities = ReferenceIdentity.equations_from_payload(
        {"equation_labels": ["(2.1)", "A.3"]}
    )

    assert [identity.signature for identity in identities] == [
        "equation:2.1",
        "equation:a.3",
    ]


def test_equation_display_labels_normalize_direct_labels_in_first_seen_order() -> None:
    labels = equation_display_labels(
        {"equation_labels": [" (2.1) ", "2.1", " Eq:Main ", "", None, "A.3"]}
    )

    assert labels == ["2.1", "eq:main", "a.3"]


def test_equation_display_labels_merge_equation_link_labels_without_duplicates() -> (
    None
):
    labels = equation_display_labels(
        {
            "equation_labels": ["(2.1)", "eq:direct"],
            "equation_link": {
                "equation_labels": ["2.1", "Eq:Linked", "eq:direct"],
            },
        }
    )

    assert labels == ["2.1", "eq:direct", "eq:linked"]


def test_equation_display_labels_use_equation_link_when_direct_labels_absent() -> None:
    labels = equation_display_labels(
        {
            "equation_link": {
                "equation_labels": ["(2.1)", " Eq:Linked ", "2.1"],
            },
        }
    )

    assert labels == ["2.1", "eq:linked"]


def test_equation_display_labels_fall_back_to_raw_parsing() -> None:
    assert equation_display_labels({"raw": "Equation (2.1)"}) == ["2.1"]


def test_equation_display_labels_malformed_direct_labels_fall_through() -> None:
    assert equation_display_labels(
        {
            "equation_labels": "2.1",
            "raw": "Equation (3.4)",
        }
    ) == ["3.4"]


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


def test_reference_signature_payload_honors_structured_absolute_parse_fields() -> None:
    signatures = ReferenceSignature.from_reference_payload(
        {
            "raw": "Theorem 9.9",
            "kind": "absolute",
            "_parsed_type": "Lemma",
            "_parsed_label": "2.1",
        }
    )

    assert [signature.to_dict() for signature in signatures] == [
        {
            "category": "target_statement",
            "key": "lemma|2.1",
            "kind": "absolute",
        }
    ]
