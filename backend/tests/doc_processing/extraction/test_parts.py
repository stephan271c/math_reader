from __future__ import annotations

from doc_processing.extraction.parts import flatten_statement_payloads


def test_flatten_statement_payloads_assigns_indices_and_part_metadata() -> None:
    flattened = flatten_statement_payloads(
        [
            (
                "part_001.json",
                {
                    "source_file": "chapter1.md",
                    "response": [
                        {"statement": "A", "type": "theorem"},
                        "not an object",
                        {"statement": "B", "type": "lemma"},
                    ],
                },
            ),
            (
                "part_002.json",
                {
                    "source_file": "chapter2.md",
                    "response": [{"statement": "C", "type": "definition"}],
                },
            ),
        ]
    )

    assert flattened.processed == 2
    assert flattened.skipped == 0
    assert flattened.source_files == ["chapter1.md", "chapter2.md"]
    assert flattened.valid_part_names == ["part_001.json", "part_002.json"]
    assert flattened.statements == [
        {
            "statement": "A",
            "type": "theorem",
            "index": 0,
            "part_file": "part_001.json",
            "part_statement_index": 0,
        },
        {
            "statement": "B",
            "type": "lemma",
            "index": 1,
            "part_file": "part_001.json",
            "part_statement_index": 2,
        },
        {
            "statement": "C",
            "type": "definition",
            "index": 2,
            "part_file": "part_002.json",
            "part_statement_index": 0,
        },
    ]


def test_flatten_statement_payloads_skips_payloads_with_missing_or_non_list_response() -> (
    None
):
    flattened = flatten_statement_payloads(
        [
            ("missing_response.json", {"source_file": "missing.md"}),
            ("object_response.json", {"source_file": "object.md", "response": {}}),
            (
                "valid.json",
                {"source_file": "valid.md", "response": [{"statement": "A"}]},
            ),
        ]
    )

    assert flattened.processed == 1
    assert flattened.skipped == 2
    assert flattened.source_files == ["valid.md"]
    assert flattened.valid_part_names == ["valid.json"]
    assert flattened.statements == [
        {
            "statement": "A",
            "index": 0,
            "part_file": "valid.json",
            "part_statement_index": 0,
        }
    ]
