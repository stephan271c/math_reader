from __future__ import annotations

from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.references.mentions import (
    extract_reference_mentions_from_text,
    extract_references_from_text,
)


def test_extract_reference_mentions_preserves_prefix_citation_locator() -> None:
    refs = extract_references_from_text(
        "By Theorem 2.1 [AB16].",
        reference_policy=ReferencePolicy(profile="gold"),
    )

    assert refs == [
        {
            "raw": "Theorem 2.1 [AB16]",
            "kind": "semantic",
            "citation": "[AB16]",
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
            "_citation_item": "AB16",
        }
    ]


def test_extract_reference_mentions_preserves_alphabetic_prefix_citation_locator() -> (
    None
):
    refs = extract_references_from_text(
        "By Theorem 2.1 [Smith].",
        reference_policy=ReferencePolicy(profile="gold"),
    )

    assert refs == [
        {
            "raw": "Theorem 2.1 [Smith]",
            "kind": "semantic",
            "citation": "[Smith]",
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
            "_citation_item": "Smith",
        }
    ]


def test_extract_reference_mentions_preserves_multi_key_prefix_citation_locator() -> (
    None
):
    refs = extract_references_from_text(
        "By Theorem 2.1 [AB16, CD17].",
        reference_policy=ReferencePolicy(profile="gold"),
    )

    assert refs == [
        {
            "raw": "Theorem 2.1 [AB16, CD17]",
            "kind": "semantic",
            "citation": "[AB16, CD17]",
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
            "_citation_item": "AB16",
        },
        {
            "raw": "Theorem 2.1 [AB16, CD17]",
            "kind": "semantic",
            "citation": "[AB16, CD17]",
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
            "_citation_item": "CD17",
        },
    ]


def test_extract_reference_mentions_preserves_alphabetic_multi_key_prefix_locator() -> (
    None
):
    refs = extract_references_from_text(
        "By Theorem 2.1 [Smith, Jones].",
        reference_policy=ReferencePolicy(profile="gold"),
    )

    assert refs == [
        {
            "raw": "Theorem 2.1 [Smith, Jones]",
            "kind": "semantic",
            "citation": "[Smith, Jones]",
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
            "_citation_item": "Smith",
        },
        {
            "raw": "Theorem 2.1 [Smith, Jones]",
            "kind": "semantic",
            "citation": "[Smith, Jones]",
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
            "_citation_item": "Jones",
        },
    ]


def test_extract_reference_mentions_preserves_grouped_citation_locator() -> None:
    refs = extract_references_from_text(
        "By [AB16, Theorem 2.1].",
        reference_policy=ReferencePolicy(profile="gold"),
    )

    assert refs == [
        {
            "raw": "[AB16, Theorem 2.1]",
            "kind": "semantic",
            "citation": "[AB16, Theorem 2.1]",
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
            "_citation_item": "AB16",
        }
    ]


def test_extract_reference_mentions_preserves_multi_key_grouped_citation_locator() -> (
    None
):
    refs = extract_references_from_text(
        "By [AB16, CD17, Theorem 2.1].",
        reference_policy=ReferencePolicy(profile="gold"),
    )

    assert refs == [
        {
            "raw": "[AB16, CD17, Theorem 2.1]",
            "kind": "semantic",
            "citation": "[AB16, CD17, Theorem 2.1]",
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
            "_citation_item": "AB16",
        },
        {
            "raw": "[AB16, CD17, Theorem 2.1]",
            "kind": "semantic",
            "citation": "[AB16, CD17, Theorem 2.1]",
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
            "_citation_item": "CD17",
        },
    ]


def test_extract_reference_mentions_preserves_alphabetic_multi_key_grouped_locator() -> (
    None
):
    refs = extract_references_from_text(
        "By [Smith, Jones, Theorem 2.1].",
        reference_policy=ReferencePolicy(profile="gold"),
    )

    assert refs == [
        {
            "raw": "[Smith, Jones, Theorem 2.1]",
            "kind": "semantic",
            "citation": "[Smith, Jones, Theorem 2.1]",
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
            "_citation_item": "Smith",
        },
        {
            "raw": "[Smith, Jones, Theorem 2.1]",
            "kind": "semantic",
            "citation": "[Smith, Jones, Theorem 2.1]",
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
            "_citation_item": "Jones",
        },
    ]


def test_extract_reference_mentions_preserves_alphabetic_grouped_citation_locator() -> (
    None
):
    refs = extract_references_from_text(
        "By [Smith, Theorem 2.1].",
        reference_policy=ReferencePolicy(profile="gold"),
    )

    assert refs == [
        {
            "raw": "[Smith, Theorem 2.1]",
            "kind": "semantic",
            "citation": "[Smith, Theorem 2.1]",
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
            "_citation_item": "Smith",
        }
    ]


def test_extract_reference_mentions_rejects_prose_polluted_citation_locator() -> None:
    refs = extract_references_from_text(
        "By [HK19, computation, Corollary 5.7] we conclude.",
        reference_policy=ReferencePolicy(profile="gold"),
    )

    assert refs == []


def test_extract_reference_mentions_guarded_textual_ignores_cite_commands() -> None:
    mentions = extract_reference_mentions_from_text(
        r"\cite{thm.2.1} and Theorem 2.1",
        reference_policy=ReferencePolicy(),
    )

    textual_mentions = [
        mention for mention in mentions if mention.metadata.get("_textual_absolute")
    ]
    assert [(mention.ref_type, mention.locator) for mention in textual_mentions] == [
        ("theorem", "2.1")
    ]


def test_extract_reference_mentions_guarded_textual_ignores_label_commands() -> None:
    mentions = extract_reference_mentions_from_text(
        r"\label{rem:3-parameter-labelings} and Remark 4",
        reference_policy=ReferencePolicy(),
    )

    textual_mentions = [
        mention for mention in mentions if mention.metadata.get("_textual_absolute")
    ]
    assert [(mention.ref_type, mention.locator) for mention in textual_mentions] == [
        ("remark", "4")
    ]


def test_extract_reference_mentions_guarded_textual_rejects_truncated_tokens() -> None:
    mentions = extract_reference_mentions_from_text(
        "See defn:3-parameter-labelings and Definition 2",
        reference_policy=ReferencePolicy(),
    )

    textual_mentions = [
        mention for mention in mentions if mention.metadata.get("_textual_absolute")
    ]
    assert [(mention.ref_type, mention.locator) for mention in textual_mentions] == [
        ("definition", "2")
    ]


def test_extract_reference_mentions_keeps_legacy_extractor_payloads() -> None:
    text = r"By \ref{thm:one}, Theorems 2.1 and 2.2, (3.4), and \cite{Smith24}."
    policy = ReferencePolicy(profile="gold")

    mentions = extract_reference_mentions_from_text(text, reference_policy=policy)
    payloads = extract_references_from_text(text, reference_policy=policy)

    assert [mention.raw_text for mention in mentions] == [
        payload["raw"] for payload in payloads
    ]
    assert any(payload.get("_textual_grouped") for payload in payloads)
    assert any(payload.get("_equation_labels") == ["3.4"] for payload in payloads)
