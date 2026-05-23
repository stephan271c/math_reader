from doc_processing.latex_utils.references.expansion import (
    expand_grouped_reference,
    split_grouped_reference_units,
)
from doc_processing.references import grouped_mentions


def test_latex_reference_expansion_reexports_grouped_reference_helpers() -> None:
    assert (
        split_grouped_reference_units is grouped_mentions.split_grouped_reference_units
    )
    assert expand_grouped_reference is grouped_mentions.expand_grouped_reference


def test_expand_grouped_reference_expands_same_type_lists_and_ranges() -> None:
    ref = {"raw": "Theorems 3.1-3.3", "kind": "absolute", "target": None}

    expanded = expand_grouped_reference(ref)

    assert [item["_parsed_type"] for item in expanded] == [
        "theorem",
        "theorem",
        "theorem",
    ]
    assert [item["_parsed_label"] for item in expanded] == ["3.1", "3.2", "3.3"]
