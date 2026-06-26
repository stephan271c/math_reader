import pytest

from doc_processing.latex_utils.references.semantics import (
    enrich_reference_classification,
    expand_reference_variants,
    merge_citation_items,
)


def test_merge_citation_items_dedupes_existing_group_and_text_sources() -> None:
    merged = merge_citation_items(
        existing=["Fixture11", "Fixture11"],
        from_groups=[{"citation_items": ["Fixture11", "Other42"]}],
        raw_text="See [Fixture11, Other42]",
        citation_value=None,
    )

    assert merged == ["Fixture11", "Other42"]


def test_enrich_reference_classification_populates_citation_details() -> None:
    ref = {
        "raw": "Glim counting theorem [Fixture11, 3.6]",
        "kind": "semantic",
    }

    enrich_reference_classification(ref)

    assert ref["citation_reference"] is True
    assert ref["citation_items"] == ["Fixture11"]
    assert ref["citation_statement_type"] == "theorem"
    assert ref["citation_statement_number"] == "3.6"
    assert ref["citation_locator"] == "3.6"
    assert ref["citation_statement_name"] == "Glim counting theorem"


@pytest.mark.parametrize(
    ("ref", "expected_items", "expected_number"),
    [
        pytest.param(
            {
                "raw": "[15, Theorem 6]",
                "kind": "semantic",
            },
            ["15"],
            "6",
            id="numeric-bracket-local-locator",
        ),
        pytest.param(
            {
                "raw": "[AB16, Thm. 1.6]",
                "kind": "semantic",
                "citation": "[AB16]",
            },
            ["AB16"],
            "1.6",
            id="keyed-bracket-local-locator",
        ),
    ],
)
def test_enrich_reference_classification_extracts_bracket_local_locator(
    ref: dict[str, object],
    expected_items: list[str],
    expected_number: str,
) -> None:
    enrich_reference_classification(ref)

    assert ref["citation_reference"] is True
    assert ref["citation_items"] == expected_items
    assert ref["citation_statement_type"] == "theorem"
    assert ref["citation_statement_number"] == expected_number
    assert ref["citation_locator"] == expected_number


def test_enrich_reference_classification_does_not_treat_citation_index_as_locator() -> (
    None
):
    ref = {
        "raw": "Glim's theorem [28]",
        "kind": "semantic",
    }

    enrich_reference_classification(ref)

    assert ref["citation_reference"] is True
    assert ref["citation_items"] == ["28"]
    assert "citation_statement_type" not in ref
    assert "citation_statement_number" not in ref


def test_enrich_reference_classification_keeps_citation_without_statement_mention() -> (
    None
):
    ref = {
        "raw": "Glim's theorem [Fixture34]",
        "kind": "semantic",
    }

    enrich_reference_classification(ref)

    assert ref["citation_reference"] is True
    assert ref["citation_items"] == ["Fixture34"]
    assert "citation_statement_type" not in ref
    assert "citation_statement_number" not in ref


def test_enrich_reference_classification_extracts_internal_statement_number() -> None:
    ref = {
        "raw": "[8, Lemma 1]",
        "kind": "semantic",
    }

    enrich_reference_classification(ref)

    assert ref["citation_items"] == ["8"]
    assert ref["citation_statement_type"] == "lemma"
    assert ref["citation_statement_number"] == "1"
    assert ref["citation_locator"] == "1"


def test_enrich_reference_classification_normalizes_absolute_citation_statement() -> (
    None
):
    ref = {
        "raw": "[5], Thm. 2.10",
        "kind": "absolute",
        "citation": "[5]",
    }

    enrich_reference_classification(ref)

    assert ref["citation_items"] == ["5"]
    assert ref["citation_statement_type"] == "theorem"
    assert ref["citation_statement_number"] == "2.10"


def test_enrich_reference_classification_normalizes_citation_command_items() -> None:
    ref = {
        "raw": r"See \cite{haka11}",
        "kind": "semantic",
        "citation": r"\cite{haka11}",
    }

    enrich_reference_classification(ref)

    assert ref["citation_reference"] is True
    assert ref["citation_items"] == ["haka11"]
    assert "citation_statement_type" not in ref


def test_expand_reference_variants_splits_multi_citation_only_reference() -> None:
    ref = {
        "raw": "[ABC01], [XYZ02]",
        "kind": "semantic",
    }

    expanded = expand_reference_variants(ref)

    assert len(expanded) == 2
    assert [item["citation"] for item in expanded] == ["[ABC01]", "[XYZ02]"]
