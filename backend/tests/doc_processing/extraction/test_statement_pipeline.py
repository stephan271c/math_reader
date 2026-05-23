from __future__ import annotations

from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.extraction.statement_pipeline import (
    _build_markdown_chunks,
    run_statement_pipeline_async,
)


def test_build_markdown_chunks_carries_absolute_offsets() -> None:
    markdown = "\n".join(
        [
            "# Section 1",
            "",
            "Repeated text appears here.",
            "",
            "## Section 2",
            "",
            "Repeated text appears here.",
            "",
        ]
    )

    chunks = _build_markdown_chunks(markdown, limit=40)

    assert len(chunks) == 2
    assert chunks[0].start < chunks[0].end <= chunks[1].start < chunks[1].end
    assert markdown[chunks[0].start : chunks[0].end] == chunks[0].source_text
    assert markdown[chunks[1].start : chunks[1].end] == chunks[1].source_text


def test_build_markdown_chunks_does_not_repeat_section_heading_in_source_text() -> None:
    markdown = "## REFERENCES\n\n" + "\n\n".join(
        f"[{idx}] reference text number {idx} with enough words to force section splitting."
        for idx in range(1, 8)
    )

    chunks = _build_markdown_chunks(markdown, limit=100)

    assert len(chunks) > 1
    assert chunks[1].source_text.startswith("[")
    assert chunks[1].start < chunks[1].end
    assert markdown[chunks[1].start : chunks[1].end] == chunks[1].source_text
    assert chunks[1].metadata["section_heading"] == "REFERENCES"


async def test_statement_pipeline_attaches_used_by_links_from_resolved_references() -> (
    None
):
    markdown = "\n\n".join(
        [
            "# Section",
            "Lemma 1. Every compact space is bounded.",
            "Lemma 1. Every compact Hausdorff space is normal.",
            "Lemma 3. Every finite cover has a subcover.",
            "Theorem 2. By Lemma 1, the claim follows.",
        ]
    )
    extraction_payloads = [
        {
            "response": [
                {
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1",
                    "statement": "Lemma 1. Every compact space is bounded.",
                    "references": [],
                    "equations": [],
                },
                {
                    "type": "Theorem",
                    "author_label": "2",
                    "system_number": "2",
                    "statement": "Theorem 2. By Lemma 1, the claim follows.",
                    "references": [
                        {"raw": "Lemma 1", "kind": "absolute", "target": "1"},
                        {
                            "raw": "Lemma 3",
                            "kind": "absolute",
                            "target": "3",
                        },
                        {
                            "raw": "Lemma 99",
                            "kind": "absolute",
                            "target": "99",
                        },
                        {
                            "raw": "Injected out-of-range",
                            "kind": "semantic",
                            "resolved_index": 99,
                        },
                    ],
                    "equations": [],
                },
                {
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1b",
                    "statement": "Lemma 1. Every compact Hausdorff space is normal.",
                    "references": [],
                    "equations": [],
                },
                {
                    "type": "Lemma",
                    "author_label": "3",
                    "system_number": "3",
                    "statement": "Lemma 3. Every finite cover has a subcover.",
                    "references": [],
                    "equations": [],
                },
            ]
        }
    ]

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks={"pages": [[{"index": 1, "content": markdown}]]},
        config=StatementPipelineConfig(),
        extraction_payloads=extraction_payloads,
    )

    statements = result["resolved_statements"]["statements"]
    lemma_one, theorem, duplicate_lemma_one, lemma_three = statements

    assert lemma_one["used_by"] == []
    assert duplicate_lemma_one["used_by"] == []
    assert theorem["used_by"] == []
    assert lemma_three["used_by"] == [
        {
            "statement_index": 1,
            "part_file": "chunk_001.json",
            "part_statement_index": 1,
            "references": [
                {
                    "raw": "Lemma 3",
                    "kind": "absolute",
                    "resolved_type": "Lemma",
                    "resolution_method": "absolute_target_registry",
                    "resolution_confidence": "high",
                }
            ],
        }
    ]
    assert [ref["raw"] for ref in theorem["references"]] == [
        "Lemma 1",
        "Lemma 3",
        "Lemma 99",
        "Injected out-of-range",
    ]
    assert (
        theorem["references"][0]["resolution_method"] == "absolute_ambiguous_candidates"
    )
    assert theorem["references"][2]["resolution_method"] == "absolute_not_found"
