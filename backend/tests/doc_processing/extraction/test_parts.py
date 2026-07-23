from __future__ import annotations

from typing import Any, cast

import pytest

from doc_processing.extraction.contracts import (
    ExtractedStatementPayload,
    NormalizedExtractionPayload,
)
from doc_processing.extraction.parts import (
    FlattenedStatement,
    admit_flattened_statements,
    attach_part_metadata,
    flatten_statement_payloads_strict,
)


def _statement(**overrides: Any) -> ExtractedStatementPayload:
    payload: dict[str, Any] = {
        "type": "Theorem",
        "author_label": "1",
        "system_number": "1",
        "inferred": False,
        "statement": "Theorem 1. Every compact group is bounded.",
        "proof": None,
        "equations": ["1.1"],
        "references": [
            {
                "raw": "Lemma 1",
                "kind": "absolute",
                "citation": None,
                "target": "1",
            }
        ],
    }
    payload.update(overrides)
    return cast(ExtractedStatementPayload, payload)


def _normalized_payload(
    *,
    source_file: str,
    response: list[ExtractedStatementPayload],
) -> NormalizedExtractionPayload:
    return {
        "source_file": source_file,
        "model": "fixture-model",
        "usage": {},
        "finish_reason": None,
        "reasoning": [],
        "raw_response_chars": 0,
        "response": response,
    }


def test_strict_flattening_assigns_indices_and_part_metadata() -> None:
    statement_a = _statement(
        statement="Theorem 1. A.",
        type="Theorem",
        author_label="1",
        system_number="1",
    )
    statement_b = _statement(
        statement="Lemma 2. B.",
        type="Lemma",
        author_label="2",
        system_number="2",
    )
    statement_c = _statement(
        statement="Definition 3. C.",
        type="Definition",
        author_label="3",
        system_number="3",
    )

    flattened = flatten_statement_payloads_strict(
        [
            (
                "part_001.json",
                _normalized_payload(
                    source_file="chapter1.md",
                    response=[statement_a, statement_b],
                ),
            ),
            (
                "part_002.json",
                _normalized_payload(
                    source_file="chapter2.md",
                    response=[statement_c],
                ),
            ),
        ]
    )

    assert flattened.processed == 2
    assert flattened.skipped == 0
    assert flattened.source_files == ["chapter1.md", "chapter2.md"]
    assert flattened.valid_part_names == ["part_001.json", "part_002.json"]
    required_flattened_keys = {
        "type",
        "author_label",
        "system_number",
        "inferred",
        "statement",
        "proof",
        "equations",
        "references",
        "index",
        "part_file",
        "part_statement_index",
    }
    assert required_flattened_keys <= set(flattened.statements[0])
    assert [statement.to_payload() for statement in flattened.statements] == [
        {
            **statement_a,
            "index": 0,
            "part_file": "part_001.json",
            "part_statement_index": 0,
        },
        {
            **statement_b,
            "index": 1,
            "part_file": "part_001.json",
            "part_statement_index": 1,
        },
        {
            **statement_c,
            "index": 2,
            "part_file": "part_002.json",
            "part_statement_index": 0,
        },
    ]


def test_attach_part_metadata_preserves_extracted_statement_payload() -> None:
    statement = _statement()

    flattened = attach_part_metadata(
        statement,
        global_index=4,
        part_file="part_003.json",
        part_statement_index=2,
    )

    assert {
        key: value
        for key, value in flattened.to_payload().items()
        if key not in {"index", "part_file", "part_statement_index"}
    } == statement
    assert flattened["index"] == 4
    assert flattened["part_file"] == "part_003.json"
    assert flattened["part_statement_index"] == 2


def _flattened_payload(**overrides: Any) -> dict[str, Any]:
    payload = {
        **_statement(),
        "index": 0,
        "part_file": "part_001.json",
        "part_statement_index": 0,
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("type", "theorem", "invalid type"),
        ("type", 1, "invalid type"),
        ("statement", 1, "not a string"),
        ("inferred", "false", "not boolean"),
        ("inferred", 0, "not boolean"),
        ("inferred", 1, "not boolean"),
        ("author_label", 1, "string.null"),
        ("proof", False, "string.null"),
        ("equations", "1.1", "string list"),
        ("equations", [1], "string list"),
        ("references", {}, "not a list"),
        ("references", ["Lemma 1"], "not an object"),
        ("index", True, "non-negative integer"),
        ("index", -1, "non-negative integer"),
        ("part_file", "", "non-empty string"),
        ("part_file", 1, "non-empty string"),
        ("part_statement_index", True, "non-negative integer"),
        ("part_statement_index", -1, "non-negative integer"),
    ],
)
def test_flattened_statement_admission_rejects_malformed_fields(
    field: str, value: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        FlattenedStatement.from_payload(_flattened_payload(**{field: value}))


@pytest.mark.parametrize("missing", ["type", "index", "part_file"])
def test_flattened_statement_admission_rejects_missing_fields(missing: str) -> None:
    payload = _flattened_payload()
    payload.pop(missing)

    with pytest.raises(ValueError, match="keys mismatch"):
        FlattenedStatement.from_payload(payload)


def test_flattened_statement_admission_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="keys mismatch"):
        FlattenedStatement.from_payload(_flattened_payload(unknown=True))


@pytest.mark.parametrize("indices", [(0, 0), (0, 2), (1, 2)])
def test_flattened_statement_collection_requires_contiguous_indices(
    indices: tuple[int, int],
) -> None:
    payloads = [
        _flattened_payload(index=index, part_statement_index=position)
        for position, index in enumerate(indices)
    ]

    with pytest.raises(ValueError, match="contiguous and zero-based"):
        admit_flattened_statements(payloads)


def test_flattened_statement_is_immutable_and_round_trips_exactly() -> None:
    payload = _flattened_payload()
    admitted = admit_flattened_statements([payload])[0]

    assert admitted.to_payload() == payload
    with pytest.raises(AttributeError):
        admitted.part_file = "replacement.json"  # type: ignore[misc]
