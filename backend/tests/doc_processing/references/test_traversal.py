from __future__ import annotations

from doc_processing.references.traversal import iter_materialized_references


def test_traversal_materializes_grouped_absolute_references_in_order() -> None:
    ref = {"raw": "Theorems 3.1-3.3", "kind": "absolute", "target": None}

    records = list(iter_materialized_references(ref))

    assert [record.kind_key for record in records] == [
        "absolute",
        "absolute",
        "absolute",
    ]
    assert [record.payload["_parsed_type"] for record in records] == [
        "theorem",
        "theorem",
        "theorem",
    ]
    assert [record.payload["_parsed_label"] for record in records] == [
        "3.1",
        "3.2",
        "3.3",
    ]
    assert [record.payload["raw"] for record in records] == [
        "Theorems 3.1-3.3",
        "Theorems 3.1-3.3",
        "Theorems 3.1-3.3",
    ]


def test_traversal_splits_and_classifies_semantic_multi_citations() -> None:
    ref = {
        "raw": "[ABC01], [XYZ02]",
        "kind": "semantic",
    }

    records = list(iter_materialized_references(ref))

    assert [record.kind_key for record in records] == ["semantic", "semantic"]
    assert [record.payload["citation"] for record in records] == [
        "[ABC01]",
        "[XYZ02]",
    ]
    assert [record.payload["citation_items"] for record in records] == [
        ["ABC01", "XYZ02"],
        ["XYZ02", "ABC01"],
    ]
    assert [record.payload["citation_reference"] for record in records] == [
        True,
        True,
    ]


def test_traversal_defaults_missing_or_non_string_kind_to_unknown() -> None:
    missing_kind = {"raw": "unclassified reference"}
    non_string_kind = {"raw": "typed strangely", "kind": 7}

    records = [
        *iter_materialized_references(missing_kind),
        *iter_materialized_references(non_string_kind),
    ]

    assert [record.kind_key for record in records] == ["unknown", "unknown"]


def test_traversal_emits_payload_copies() -> None:
    ref = {"raw": "Lemma 1", "kind": "absolute", "target": None}

    [record] = list(iter_materialized_references(ref))
    record.payload["target"] = "changed"

    assert ref["target"] is None
