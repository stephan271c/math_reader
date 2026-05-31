from doc_processing.latex_utils.references import expansion
from doc_processing.references import grouped_mentions


def test_latex_reference_expansion_reexports_grouped_reference_helpers() -> None:
    assert (
        expansion.split_grouped_reference_units
        is grouped_mentions.split_grouped_reference_units
    )
    assert (
        expansion.expand_grouped_reference is grouped_mentions.expand_grouped_reference
    )


def test_expand_grouped_reference_expands_same_type_lists_and_ranges() -> None:
    ref = {"raw": "Theorems 3.1-3.3", "kind": "absolute", "target": None}

    expanded = expansion.expand_grouped_reference(ref)

    assert [
        (
            item["_parsed_type"],
            item["_parsed_label"],
            item["target"],
            item["grouped_atomic"],
        )
        for item in expanded
    ] == [
        ("theorem", "3.1", "3.1", True),
        ("theorem", "3.2", "3.2", True),
        ("theorem", "3.3", "3.3", True),
    ]
