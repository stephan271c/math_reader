from doc_processing.latex_utils.references.semantics import (
    enrich_reference_classification,
    expand_reference_variants,
    merge_citation_items,
    parse_citation_statement_details,
)


def test_parse_citation_statement_details_extracts_named_locator() -> None:
    raw = "Glim counting theorem [Fixture11, 3.6]"

    details = parse_citation_statement_details(
        raw_text=raw,
        citation_token="[Fixture11, 3.6]",
        citation_groups=[
            {
                "payload": "Fixture11, 3.6",
                "citation_items": ["Fixture11"],
                "locator_text": "3.6",
            }
        ],
    )

    assert details["citation_statement_type"] == "theorem"
    assert details["citation_statement_number"] == "3.6"
    assert details["citation_locator"] == "3.6"
    assert details["citation_statement_name"] == "Glim counting theorem"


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


def test_expand_reference_variants_splits_multi_citation_only_reference() -> None:
    ref = {
        "raw": "[ABC01], [XYZ02]",
        "kind": "semantic",
    }

    expanded = expand_reference_variants(ref)

    assert len(expanded) == 2
    assert [item["citation"] for item in expanded] == ["[ABC01]", "[XYZ02]"]
