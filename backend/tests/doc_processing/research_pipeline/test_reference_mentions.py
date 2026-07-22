from __future__ import annotations

import pytest

from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.tex_source.latex_utils.references.mentions import (
    extract_reference_mentions_from_text,
)
from doc_processing.research_pipeline.s05_postprocess.reference_mentions import (
    extract_references_from_text,
)


def _citation_locator_payloads(
    *,
    raw: str,
    citation: str,
    citation_items: tuple[str, ...],
) -> list[dict[str, object]]:
    return [
        {
            "raw": raw,
            "kind": "semantic",
            "citation": citation,
            "target": None,
            "citation_statement_type": "theorem",
            "citation_statement_number": "2.1",
            "citation_locator": "2.1",
            "_citation_item": citation_item,
        }
        for citation_item in citation_items
    ]


@pytest.mark.parametrize(
    ("text", "expected_refs"),
    [
        (
            "By Theorem 2.1 [AB16].",
            _citation_locator_payloads(
                raw="Theorem 2.1 [AB16]",
                citation="[AB16]",
                citation_items=("AB16",),
            ),
        ),
        (
            "By Theorem 2.1 [Smith].",
            _citation_locator_payloads(
                raw="Theorem 2.1 [Smith]",
                citation="[Smith]",
                citation_items=("Smith",),
            ),
        ),
        (
            "By Theorem 2.1 [AB16, CD17].",
            _citation_locator_payloads(
                raw="Theorem 2.1 [AB16, CD17]",
                citation="[AB16, CD17]",
                citation_items=("AB16", "CD17"),
            ),
        ),
        (
            "By Theorem 2.1 [Smith, Jones].",
            _citation_locator_payloads(
                raw="Theorem 2.1 [Smith, Jones]",
                citation="[Smith, Jones]",
                citation_items=("Smith", "Jones"),
            ),
        ),
        (
            "By [AB16, Theorem 2.1].",
            _citation_locator_payloads(
                raw="[AB16, Theorem 2.1]",
                citation="[AB16, Theorem 2.1]",
                citation_items=("AB16",),
            ),
        ),
        (
            "By [AB16, CD17, Theorem 2.1].",
            _citation_locator_payloads(
                raw="[AB16, CD17, Theorem 2.1]",
                citation="[AB16, CD17, Theorem 2.1]",
                citation_items=("AB16", "CD17"),
            ),
        ),
        (
            "By [Smith, Jones, Theorem 2.1].",
            _citation_locator_payloads(
                raw="[Smith, Jones, Theorem 2.1]",
                citation="[Smith, Jones, Theorem 2.1]",
                citation_items=("Smith", "Jones"),
            ),
        ),
        (
            "By [Smith, Theorem 2.1].",
            _citation_locator_payloads(
                raw="[Smith, Theorem 2.1]",
                citation="[Smith, Theorem 2.1]",
                citation_items=("Smith",),
            ),
        ),
    ],
    ids=[
        "prefix-single",
        "prefix-alpha-single",
        "prefix-multi",
        "prefix-alpha-multi",
        "grouped-single",
        "grouped-multi",
        "grouped-alpha-multi",
        "grouped-alpha-single",
    ],
)
def test_extract_reference_mentions_preserves_citation_locator_payloads(
    text: str,
    expected_refs: list[dict[str, object]],
) -> None:
    refs = extract_references_from_text(
        text,
        reference_policy=ReferencePolicy(profile="gold"),
    )

    assert refs == expected_refs


@pytest.mark.parametrize(
    "citation_group",
    [
        "[AB16, CD17, Theorem 2.1]",
        "[Smith, Jones, Theorem 2.1]",
    ],
)
def test_semantic_group_items_are_independent_mentions_with_one_raw_span(
    citation_group: str,
) -> None:
    text = f"By {citation_group}."

    mentions = extract_reference_mentions_from_text(
        text, reference_policy=ReferencePolicy(profile="gold")
    )

    assert [mention.citation_items for mention in mentions] == [
        (citation_group.split(",")[0].removeprefix("["),),
        (citation_group.split(",")[1].strip(),),
    ]
    assert [mention.raw_text for mention in mentions] == [citation_group] * 2
    assert len({(mention.char_start, mention.char_end) for mention in mentions}) == 1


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
