from __future__ import annotations

import pymupdf

from doc_processing.extraction.contracts import (
    EnrichmentConfig,
    ExtractionConfig,
    StatementPipelineConfig,
)
from doc_processing.extraction.statement_pipeline import (
    MarkdownChunk,
    _build_markdown_chunks,
    _run_llm_extraction,
    run_statement_pipeline_async,
)
from doc_processing.layout.pdf_line_index import build_pdf_line_index


def _statement_payload(
    *,
    statement: str,
    proof: str | None = None,
    statement_type: str = "Theorem",
) -> dict:
    return {
        "type": statement_type,
        "author_label": "1",
        "system_number": "1",
        "statement": statement,
        "proof": proof,
        "references": [],
        "equations": [],
    }


def _build_pdf(lines: list[str]) -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=360, height=400)
    y = 72.0
    for line in lines:
        page.insert_text((48, y), line, fontsize=12)
        y += 18.0
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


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


async def test_llm_extraction_passes_custom_provider_to_client(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _FakeClient:
        async def close(self) -> None:
            captured["closed"] = True

    def fake_get_client(**kwargs):
        captured["client_kwargs"] = kwargs
        return _FakeClient()

    async def fake_send_llm_request(client, content, system_prompt, model):
        captured["request_model"] = model
        return {"raw": "completion"}

    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline.get_client", fake_get_client
    )
    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline.send_llm_request",
        fake_send_llm_request,
    )
    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline.normalize_extraction_completion",
        lambda path, completion: {"response": []},
    )

    parts = await _run_llm_extraction(
        [
            MarkdownChunk(
                chunk_id="chunk_001",
                source_text="Theorem 1. Test.",
                start=0,
                end=16,
                metadata={},
            )
        ],
        ExtractionConfig(
            api_key="frontend-key",
            base_url="https://api.z.ai/api/paas/v4/",
            custom_llm_provider="zai",
            model="glm-5.1",
            concurrency=1,
            delay_seconds=0,
            delay_after_request=0,
        ),
    )

    assert captured["client_kwargs"] == {
        "api_key": "frontend-key",
        "base_url": "https://api.z.ai/api/paas/v4/",
        "custom_llm_provider": "zai",
    }
    assert captured["request_model"] == "glm-5.1"
    assert captured["closed"] is True
    assert len(parts) == 1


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


async def test_statement_pipeline_ignores_initial_progress_callback_failure() -> None:
    statement_text = "Theorem 1. Every compact group is bounded."
    markdown = "\n\n".join(["# Section", statement_text])

    async def progress_callback(_completed: int, _total: int) -> None:
        raise RuntimeError("progress backend unavailable")

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks={"pages": [[{"index": 1, "content": statement_text}]]},
        config=StatementPipelineConfig(),
        extraction_payloads=[
            {
                "response": [
                    _statement_payload(statement=statement_text),
                ]
            }
        ],
        progress_callback=progress_callback,
    )

    assert result["extraction"]["processed"] == 1
    assert result["resolved_statements"]["statements"][0]["statement"] == statement_text


async def test_statement_pipeline_attaches_proof_offsets_from_same_part() -> None:
    statement_text = "Theorem 1. Every compact group is bounded."
    proof_text = "Proof. Choose any compatible metric and take its diameter."
    markdown = "\n\n".join(["# Section", statement_text, proof_text])

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks={
            "pages": [
                [
                    {
                        "index": 1,
                        "content": statement_text,
                        "bbox_2d": [10, 10, 200, 30],
                    },
                    {
                        "index": 2,
                        "content": proof_text,
                        "bbox_2d": [10, 40, 200, 60],
                    },
                ]
            ]
        },
        config=StatementPipelineConfig(),
        extraction_payloads=[
            {
                "response": [
                    _statement_payload(statement=statement_text, proof=proof_text)
                ]
            }
        ],
    )

    statement = result["resolved_statements"]["statements"][0]
    statement_start = markdown.index(statement_text)
    proof_start = markdown.index(proof_text)

    assert statement["source_offsets"] == {
        "start": statement_start,
        "end": statement_start + len(statement_text),
    }
    assert statement["document_offsets"] == {
        "start": statement_start,
        "end": statement_start + len(statement_text),
    }
    assert statement["proof_source_offsets"] == {
        "start": proof_start,
        "end": proof_start + len(proof_text),
    }
    assert statement["proof_document_offsets"] == {
        "start": proof_start,
        "end": proof_start + len(proof_text),
    }
    assert statement["highlight_regions"]
    assert statement["proof_highlight_regions"]
    assert statement["highlight_regions"] != statement["proof_highlight_regions"]


async def test_statement_pipeline_sets_empty_proof_metadata_without_proof() -> None:
    statement_text = "Lemma 1. Every finite group has an identity."
    markdown = "\n\n".join(["# Section", statement_text])

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks={"pages": [[{"index": 1, "content": statement_text}]]},
        config=StatementPipelineConfig(),
        extraction_payloads=[
            {"response": [_statement_payload(statement=statement_text, proof=None)]}
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["proof_source_offsets"] is None
    assert statement["proof_document_offsets"] is None
    assert statement["proof_highlight_regions"] == []
    assert statement["proof_line_regions"] == []


async def test_statement_pipeline_leaves_unalignable_proof_metadata_empty() -> None:
    statement_text = "Proposition 1. Every idempotent map fixes its image."
    proof_text = "Proof. This proof was summarized and cannot be aligned."
    markdown = "\n\n".join(["# Section", statement_text, "A different proof is here."])

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks={"pages": [[{"index": 1, "content": statement_text}]]},
        config=StatementPipelineConfig(),
        extraction_payloads=[
            {
                "response": [
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Proposition",
                    )
                ]
            }
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["document_offsets"]["start"] == markdown.index(statement_text)
    assert statement["proof_source_offsets"] is None
    assert statement["proof_document_offsets"] is None
    assert statement["proof_highlight_regions"] == []
    assert statement["proof_line_regions"] == []


async def test_statement_pipeline_falls_back_to_ocr_regions_for_unaligned_proof() -> (
    None
):
    statement_text = "Proposition 2. Every projection is idempotent."
    proof_text = "Proof. Applying the projection twice gives the same result."
    markdown = "\n\n".join(["# Section", statement_text])

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks={
            "pages": [
                [
                    {
                        "index": 1,
                        "content": statement_text,
                        "bbox_2d": [10, 10, 200, 30],
                    },
                    {
                        "index": 2,
                        "content": proof_text,
                        "bbox_2d": [10, 40, 200, 60],
                    },
                ]
            ]
        },
        config=StatementPipelineConfig(
            enrichment=EnrichmentConfig(highlight_max_block_span=1)
        ),
        extraction_payloads=[
            {
                "response": [
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Proposition",
                    )
                ]
            }
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["proof_source_offsets"] is None
    assert statement["proof_document_offsets"] is None
    assert statement["proof_highlight_regions"]
    assert statement["proof_highlight_regions"][0]["global_block_index"] == 1


async def test_statement_pipeline_resolves_proof_line_regions_separately() -> None:
    statement_text = "Theorem 1. The operator is bounded."
    proof_text = "Proof. Apply the uniform boundedness principle."
    markdown = "\n".join([statement_text, proof_text])
    pdf_bytes = _build_pdf([statement_text, proof_text])
    line_index = build_pdf_line_index(pdf_bytes)
    assert line_index is not None
    statement_line, proof_line = line_index["lines"]

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks={
            "pages": [
                [
                    {
                        "index": 1,
                        "content": statement_text,
                        "bbox_2d": statement_line["bbox_2d"],
                    },
                    {
                        "index": 2,
                        "content": proof_text,
                        "bbox_2d": proof_line["bbox_2d"],
                    },
                ]
            ]
        },
        source_pdf=pdf_bytes,
        config=StatementPipelineConfig(),
        extraction_payloads=[
            {
                "response": [
                    _statement_payload(statement=statement_text, proof=proof_text)
                ]
            }
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]
    assert [
        region["global_line_index"] for region in statement["proof_line_regions"]
    ] == [1]
