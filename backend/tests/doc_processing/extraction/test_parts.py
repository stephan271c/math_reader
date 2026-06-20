from __future__ import annotations

from typing import Any

import pytest

from doc_processing.extraction.parts import (
    ExtractionPartPayloadError,
    attach_part_metadata,
    flatten_statement_payloads_legacy_tolerant,
    flatten_statement_payloads_strict,
)


def _statement(**overrides: Any) -> dict[str, Any]:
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
    return payload


def test_legacy_tolerant_flattening_assigns_indices_and_part_metadata() -> None:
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

    flattened = flatten_statement_payloads_legacy_tolerant(
        [
            (
                "part_001.json",
                {
                    "source_file": "chapter1.md",
                    "response": [
                        statement_a,
                        "not an object",
                        statement_b,
                    ],
                },
            ),
            (
                "part_002.json",
                {
                    "source_file": "chapter2.md",
                    "response": [statement_c],
                },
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
            "part_statement_index": 2,
        },
        {
            **statement_c,
            "index": 2,
            "part_file": "part_002.json",
            "part_statement_index": 0,
        },
    ]


def test_legacy_tolerant_flattening_skips_missing_or_non_list_response() -> None:
    flattened = flatten_statement_payloads_legacy_tolerant(
        [
            ("missing_response.json", {"source_file": "missing.md"}),
            ("object_response.json", {"source_file": "object.md", "response": {}}),
            (
                "valid.json",
                {"source_file": "valid.md", "response": [_statement()]},
            ),
        ]
    )

    assert flattened.processed == 1
    assert flattened.skipped == 2
    assert flattened.source_files == ["valid.md"]
    assert flattened.valid_part_names == ["valid.json"]
    assert flattened.statements == [
        {
            **_statement(),
            "index": 0,
            "part_file": "valid.json",
            "part_statement_index": 0,
        }
    ]


@pytest.mark.parametrize(
    ("part_name", "payload", "message"),
    [
        (
            "missing_response.json",
            {"source_file": "missing.md"},
            r"missing_response\.json.*payload\['response'\].*got missing",
        ),
        (
            "object_response.json",
            {"source_file": "object.md", "response": {}},
            r"object_response\.json.*payload\['response'\].*got dict",
        ),
    ],
)
def test_strict_flattening_rejects_missing_or_non_list_response(
    part_name: str,
    payload: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ExtractionPartPayloadError, match=message):
        flatten_statement_payloads_strict([(part_name, payload)])


def test_strict_flattening_rejects_non_object_response_items() -> None:
    with pytest.raises(
        ExtractionPartPayloadError,
        match=r"chunk_001\.json response\[1\].*got str",
    ):
        flatten_statement_payloads_strict(
            [
                (
                    "chunk_001.json",
                    {"source_file": "chunk_001.md", "response": [_statement(), "bad"]},
                )
            ]
        )


def test_strict_flattening_qualifies_malformed_statement_payload_errors() -> None:
    malformed_statement = {"type": "Theorem", "statement": "Missing required keys."}

    with pytest.raises(
        ExtractionPartPayloadError,
        match=r"chunk_001\.json response\[0\].*statement payload contract",
    ) as exc_info:
        flatten_statement_payloads_strict(
            [
                (
                    "chunk_001.json",
                    {
                        "source_file": "chunk_001.md",
                        "response": [malformed_statement],
                    },
                )
            ]
        )

    assert isinstance(exc_info.value.__cause__, ValueError)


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


@pytest.mark.parametrize(
    "malformed_statement",
    [
        {"type": "Theorem", "statement": "Missing required extraction keys."},
        _statement(
            references=[
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1",
                    "extra": True,
                }
            ]
        ),
    ],
)
def test_production_flattening_rejects_malformed_statement_payloads(
    malformed_statement: dict[str, Any],
) -> None:
    with pytest.raises(ValueError):
        attach_part_metadata(
            malformed_statement,
            global_index=0,
            part_file="part_001.json",
            part_statement_index=0,
        )

    with pytest.raises(ValueError):
        flatten_statement_payloads_legacy_tolerant(
            [
                (
                    "part_001.json",
                    {"source_file": "chapter.md", "response": [malformed_statement]},
                )
            ]
        )


def test_production_metadata_attachment_rejects_partial_fixture_payloads() -> None:
    partial_statement = {"statement": "Fixture statement.", "type": "theorem"}

    with pytest.raises(ValueError):
        attach_part_metadata(
            partial_statement,
            global_index=0,
            part_file="part_001.json",
            part_statement_index=0,
        )
