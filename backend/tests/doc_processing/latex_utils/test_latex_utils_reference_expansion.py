from doc_processing.latex_utils.references import expansion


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
