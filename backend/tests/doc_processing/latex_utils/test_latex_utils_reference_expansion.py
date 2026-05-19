from doc_processing.latex_utils.references.expansion import (
    expand_grouped_reference,
    split_grouped_reference_units,
)


def test_split_grouped_reference_units_handles_mixed_type_phrase() -> None:
    assert split_grouped_reference_units("Proposition 4.1 and Remark 4.2") == [
        "Proposition 4.1",
        "Remark 4.2",
    ]


def test_expand_grouped_reference_expands_same_type_lists_and_ranges() -> None:
    ref = {"raw": "Theorems 3.1-3.3", "kind": "absolute", "target": None}

    expanded = expand_grouped_reference(ref)

    assert [item["_parsed_type"] for item in expanded] == [
        "theorem",
        "theorem",
        "theorem",
    ]
    assert [item["_parsed_label"] for item in expanded] == ["3.1", "3.2", "3.3"]


def test_expand_grouped_reference_leaves_ambiguous_unit_unexpanded() -> None:
    ref = {"raw": "Lemma 4, item iii)", "kind": "absolute", "target": None}

    expanded = expand_grouped_reference(ref)

    assert len(expanded) == 1
    assert expanded[0]["raw"] == "Lemma 4, item iii)"
    assert "_parsed_type" not in expanded[0]
