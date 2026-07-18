from __future__ import annotations

from typing import Any, cast

from doc_processing.extraction.contracts import (
    ExtractedStatementPayload,
    NormalizedExtractionPayload,
)
from doc_processing.extraction.parts import (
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
    assert flattened.statements == [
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
        for key, value in flattened.items()
        if key not in {"index", "part_file", "part_statement_index"}
    } == statement
    assert flattened["index"] == 4
    assert flattened["part_file"] == "part_003.json"
    assert flattened["part_statement_index"] == 2
