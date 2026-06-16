import pytest

from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.references.mentions import (
    extract_references_from_text,
)


def test_gold_profile_disables_generic_bracket_citations() -> None:
    text = "Intervals like [a,b], [0,T], [-1,0], [T] should not become citations."
    refs = extract_references_from_text(
        text, reference_policy=ReferencePolicy(profile="gold")
    )
    semantic = [ref for ref in refs if ref["kind"] == "semantic"]

    assert semantic == []


def test_legacy_profile_keeps_generic_bracket_citations() -> None:
    text = "See [12] and [smith24]."
    refs = extract_references_from_text(
        text,
        reference_policy=ReferencePolicy(
            profile="legacy",
            enable_bracket_citations=True,
            textual_absolute_mode="legacy",
        ),
    )
    semantic_raw = sorted(ref["raw"] for ref in refs if ref["kind"] == "semantic")

    assert semantic_raw == ["[12]", "[smith24]"]


def test_cite_command_still_parsed_in_gold_profile() -> None:
    text = r"By \cite{smith24}."
    refs = extract_references_from_text(
        text, reference_policy=ReferencePolicy(profile="gold")
    )
    semantic_refs = [ref for ref in refs if ref["kind"] == "semantic"]

    assert semantic_refs == [
        {
            "raw": r"\cite{smith24}",
            "kind": "semantic",
            "citation": "[smith24]",
            "target": None,
            "_citation_item": "smith24",
        }
    ]


@pytest.mark.parametrize(
    ("text", "expected_absolute_raw"),
    [
        pytest.param(
            r"\cite[Theorem 3.1]{foo} and Theorem 4.2.",
            ["Theorem 4.2"],
            id="mask-cite-optional-argument",
        ),
        pytest.param(
            "By Theorem 1], we conclude.",
            [],
            id="reject-low-confidence-label",
        ),
        pytest.param(
            r"See \ref{defn:3-parameter-labelings}.",
            [r"\ref{defn:3-parameter-labelings}"],
            id="preserve-hyphenated-ref-arg",
        ),
        pytest.param(
            "By Theorem 12 we conclude.",
            ["Theorem 12"],
            id="accept-integer-label",
        ),
        pytest.param(
            "Under Assumptions 1-3 we conclude.",
            ["Assumptions 1-3"],
            id="grouped-assumption-range",
        ),
        pytest.param(
            "Assumptions 1.1-1.4 and Theorems 2.1 and 2.2 are in force.",
            ["Assumptions 1.1-1.4", "Theorems 2.1 and 2.2"],
            id="grouped-decimal-range",
        ),
        pytest.param(
            "By Algorithm 1 we conclude.",
            ["Algorithm 1"],
            id="algorithm-surface-reference",
        ),
    ],
)
def test_guarded_textual_mode_absolute_reference_extraction(
    text: str, expected_absolute_raw: list[str]
) -> None:
    refs = extract_references_from_text(
        text, reference_policy=ReferencePolicy(profile="gold")
    )
    absolute_raw = [ref["raw"] for ref in refs if ref["kind"] == "absolute"]

    assert absolute_raw == expected_absolute_raw
