from doc_processing.latex_utils.references.expansion import (
    expand_grouped_reference,
    split_grouped_reference_units,
)


def test_split_grouped_reference_units_handles_mixed_type_phrase() -> None:
    assert split_grouped_reference_units("Proposition 4.1 and Remark 4.2") == [
        "Proposition 4.1",
        "Remark 4.2",
    ]


def test_split_grouped_reference_units_handles_plural_then_new_type() -> None:
    assert split_grouped_reference_units("lemmas 2, 3, and 4, and theorem 5") == [
        "lemmas 2, 3, and 4",
        "theorem 5",
    ]


def test_split_grouped_reference_units_keeps_single_type_unit_together() -> None:
    assert split_grouped_reference_units("Lemmas 2, 3, and 4") == ["Lemmas 2, 3, and 4"]


def test_expand_grouped_reference_expands_same_type_lists_and_ranges() -> None:
    ref = {"raw": "Theorems 3.1-3.3", "kind": "absolute", "target": None}

    expanded = expand_grouped_reference(ref)

    assert [item["_parsed_type"] for item in expanded] == [
        "theorem",
        "theorem",
        "theorem",
    ]
    assert [item["_parsed_label"] for item in expanded] == ["3.1", "3.2", "3.3"]
    assert all(item["raw"] == "Theorems 3.1-3.3" for item in expanded)


def test_expand_grouped_reference_expands_mixed_type_units() -> None:
    ref = {
        "raw": "Lemma 2, Proposition 3, and Theorem 4",
        "kind": "absolute",
        "target": None,
    }

    expanded = expand_grouped_reference(ref)

    assert [item["_parsed_type"] for item in expanded] == [
        "lemma",
        "proposition",
        "theorem",
    ]
    assert [item["_parsed_label"] for item in expanded] == ["2", "3", "4"]
    assert all(
        item["raw"] == "Lemma 2, Proposition 3, and Theorem 4" for item in expanded
    )


def test_expand_grouped_reference_expands_assumption_ranges_with_zero_padding() -> None:
    ref = {"raw": "Assumptions 1-3 and 05", "kind": "absolute", "target": None}

    expanded = expand_grouped_reference(ref)

    assert [item["_parsed_label"] for item in expanded] == ["1", "2", "3", "5"]


def test_expand_grouped_reference_dedupes_in_order() -> None:
    ref = {"raw": "Lemmas 2, 2, and 3", "kind": "absolute", "target": None}

    expanded = expand_grouped_reference(ref)

    assert [item["_parsed_label"] for item in expanded] == ["2", "3"]


def test_expand_grouped_reference_leaves_ambiguous_unit_unexpanded() -> None:
    ref = {"raw": "Lemma 4, item iii)", "kind": "absolute", "target": None}

    expanded = expand_grouped_reference(ref)

    assert len(expanded) == 1
    assert expanded[0]["raw"] == "Lemma 4, item iii)"
    assert "_parsed_type" not in expanded[0]
