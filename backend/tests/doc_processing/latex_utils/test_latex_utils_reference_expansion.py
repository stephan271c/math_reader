import pytest

from doc_processing.latex_utils.references import expansion


@pytest.mark.parametrize(
    ("raw", "expected_units"),
    [
        pytest.param(
            "Proposition 4.1 and Remark 4.2",
            ["Proposition 4.1", "Remark 4.2"],
            id="mixed-type-two-units",
        ),
        pytest.param(
            "lemmas 2, 3, and 4, and theorem 5",
            ["lemmas 2, 3, and 4", "theorem 5"],
            id="plural-list-then-new-type",
        ),
        pytest.param(
            "Lemmas 2, 3, and 4",
            ["Lemmas 2, 3, and 4"],
            id="single-type-list-stays-one-unit",
        ),
    ],
)
def test_split_grouped_reference_units_preserves_distinct_reference_units(
    raw: str,
    expected_units: list[str],
) -> None:
    assert expansion.split_grouped_reference_units(raw) == expected_units


@pytest.mark.parametrize(
    ("raw", "expected_type", "expected_labels"),
    [
        pytest.param(
            "Theorems 3.1-3.3",
            "theorem",
            ["3.1", "3.2", "3.3"],
            id="theorem-decimal-range",
        ),
        pytest.param(
            "Assumptions 1-3 and 05",
            "assumption",
            ["1", "2", "3", "5"],
            id="assumption-range-zero-padding",
        ),
    ],
)
def test_expand_grouped_reference_expands_same_type_locator_lists_and_ranges(
    raw: str,
    expected_type: str,
    expected_labels: list[str],
) -> None:
    ref = {"raw": raw, "kind": "absolute", "target": None}

    expanded = expansion.expand_grouped_reference(ref)

    assert [
        (
            item["_parsed_type"],
            item["_parsed_label"],
            item["target"],
            item["grouped_atomic"],
            item["group_member_raw"],
        )
        for item in expanded
    ] == [
        (
            expected_type,
            label,
            label,
            True,
            f"{expected_type.title()} {label}",
        )
        for label in expected_labels
    ]


def test_expand_grouped_reference_expands_mixed_type_units() -> None:
    ref = {
        "raw": "Lemma 2, Proposition 3, and Theorem 4",
        "kind": "absolute",
        "target": None,
    }

    expanded = expansion.expand_grouped_reference(ref)

    assert [item["_parsed_type"] for item in expanded] == [
        "lemma",
        "proposition",
        "theorem",
    ]
    assert [item["_parsed_label"] for item in expanded] == ["2", "3", "4"]
    assert all(
        item["raw"] == "Lemma 2, Proposition 3, and Theorem 4" for item in expanded
    )


def test_expand_grouped_reference_dedupes_in_order() -> None:
    ref = {"raw": "Lemmas 2, 2, and 3", "kind": "absolute", "target": None}

    expanded = expansion.expand_grouped_reference(ref)

    assert [item["_parsed_label"] for item in expanded] == ["2", "3"]


def test_expand_grouped_reference_leaves_ambiguous_unit_unexpanded() -> None:
    ref = {"raw": "Lemma 4, item iii)", "kind": "absolute", "target": None}

    expanded = expansion.expand_grouped_reference(ref)

    assert len(expanded) == 1
    assert expanded[0]["raw"] == "Lemma 4, item iii)"
    assert "_parsed_type" not in expanded[0]
