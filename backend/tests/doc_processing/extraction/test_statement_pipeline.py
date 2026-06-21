from __future__ import annotations

import inspect
import math
from copy import deepcopy
from dataclasses import replace

import pymupdf
import pytest

from doc_processing.extraction import region_enrichment as region_enrichment_module
from doc_processing.extraction import statement_spans as statement_spans_module
from doc_processing.extraction.contracts import (
    EnrichmentConfig,
    ExtractionConfig,
    StatementPipelineConfig,
)
from doc_processing.extraction.chunks import MarkdownChunk, build_markdown_chunks
from doc_processing.extraction.extraction_runner import (
    ExtractionPart,
    _run_llm_extraction,
    build_extraction_run_key,
)
from doc_processing.extraction.parts import (
    ExtractionPartPayloadError,
    FlattenedStatements,
)
from doc_processing.extraction.region_enrichment import (
    _attach_statement_regions,
    _empty_span_counts,
    _flatten_extraction_parts,
    attach_proof_location,
    attach_statement_location,
)
from doc_processing.extraction.statement_pipeline import (
    run_statement_pipeline,
    run_statement_pipeline_async,
)
from doc_processing.extraction.statement_spans import (
    ExtractionSpanMismatchError,
    LocatedSpan,
    _NextStatementBoundary,
    _exact_suffix_anchor_candidates,
    _partial_statement_recovery_window,
)
from doc_processing.layout.bbox_index import (
    GlmOcrTextBlock,
    OcrBlocksPayload,
    OcrPageBlocks,
)
from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    build_document_layout_context,
)
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.layout_region_types import LineRegion, PdfRegion
from doc_processing.layout.pdf_line_index import PdfLineIndex, build_pdf_line_index
from doc_processing.statement_span_validation import STATEMENT_SPAN_MATCH_KINDS


def test_empty_span_counts_uses_shared_statement_span_match_kinds() -> None:
    assert tuple(_empty_span_counts()) == STATEMENT_SPAN_MATCH_KINDS


def test_statement_pipeline_signatures_accept_only_canonical_layout_input() -> None:
    assert (
        "ocr_blocks" not in inspect.signature(run_statement_pipeline_async).parameters
    )
    assert "ocr_blocks" not in inspect.signature(run_statement_pipeline).parameters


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
        "inferred": False,
        "statement": statement,
        "proof": proof,
        "references": [],
        "equations": [],
    }


def _normalized_payload(*, source_file: str, response: list[object]) -> dict:
    return {
        "source_file": source_file,
        "model": "fixture-model",
        "usage": {},
        "finish_reason": None,
        "reasoning": [],
        "raw_response_chars": 0,
        "response": response,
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


def _pdf_backed_layout_context(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: OcrBlocksPayload,
) -> PdfBackedDocumentLayoutContext:
    return build_document_layout_context(
        document_id=document_id,
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        pdf_line_index=build_pdf_line_index(_build_pdf([markdown_text])),
    )


def _build_pdf_pages(
    pages: list[list[str]],
    *,
    page_height: float = 400.0,
    y_starts: list[float] | None = None,
) -> bytes:
    document = pymupdf.open()
    for page_index, lines in enumerate(pages):
        page = document.new_page(width=360, height=page_height)
        y = y_starts[page_index] if y_starts is not None else 72.0
        for line in lines:
            page.insert_text((48, y), line, fontsize=12)
            y += 18.0
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def _ocr_block(
    index: int,
    content: str,
    *,
    bbox_2d: list[int] | None = None,
) -> GlmOcrTextBlock:
    bbox = (
        list(bbox_2d)
        if bbox_2d
        else [
            10,
            20 * index,
            200,
            20 * index + 12,
        ]
    )
    x0, y0, x1, y1 = bbox
    return {
        "index": index,
        "label": "text",
        "native_label": "plain_text",
        "bbox_2d": bbox,
        "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "content": content,
    }


def _ocr_1000_bbox_from_pdf_bbox(
    line_index: PdfLineIndex,
    bbox: list[float] | PdfRect,
    *,
    page_index: int,
) -> list[int]:
    page = next(page for page in line_index.pages if page.page_index == page_index)
    values = bbox.to_list() if isinstance(bbox, PdfRect) else bbox
    return [
        math.floor(values[0] / page.width * 1000.0),
        math.floor(values[1] / page.height * 1000.0),
        math.ceil(values[2] / page.width * 1000.0),
        math.ceil(values[3] / page.height * 1000.0),
    ]


def _ocr_blocks_from_lines(
    *,
    page_lines: list[list[str]],
    source_pdf: bytes,
) -> OcrBlocksPayload:
    line_index = build_pdf_line_index(source_pdf)

    pages: OcrBlocksPayload = []
    for page_index, lines in enumerate(page_lines):
        page_line_ids = line_index.page_to_lines[page_index]
        page_blocks: OcrPageBlocks = []
        for local_index, (line_text, line_id) in enumerate(
            zip(lines, page_line_ids, strict=True),
            start=1,
        ):
            page_blocks.append(
                _ocr_block(
                    local_index,
                    line_text,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        line_index,
                        line_index.lines[line_id].bbox_2d,
                        page_index=page_index,
                    ),
                )
            )
        pages.append(page_blocks)
    return pages


def test_location_attachment_helpers_preserve_enrichment_shape() -> None:
    statement = {
        "index": 0,
        "statement": "Theorem 1. Test.",
    }
    pdf_regions: list[PdfRegion] = [
        {
            "page_index": 0,
            "bbox_2d": [1.0, 2.0, 3.0, 4.0],
            "coordinate_space": "pdf_page",
        }
    ]
    line_regions: list[LineRegion] = [
        {
            "page_index": 0,
            "block_index": 1,
            "line_index": 2,
            "global_line_index": 2,
            "bbox_2d": [1.0, 2.0, 3.0, 4.0],
            "polygon": [[1.0, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0]],
            "text_excerpt": "Theorem 1. Test.",
        }
    ]
    proof_pdf_regions: list[PdfRegion] = [
        {
            "page_index": 0,
            "bbox_2d": [4.0, 5.0, 6.0, 7.0],
            "coordinate_space": "pdf_page",
        }
    ]
    proof_line_regions: list[LineRegion] = [
        {
            "page_index": 0,
            "block_index": 1,
            "line_index": 3,
            "global_line_index": 3,
            "bbox_2d": [4.0, 5.0, 6.0, 7.0],
            "polygon": [[4.0, 5.0], [6.0, 5.0], [6.0, 7.0], [4.0, 7.0]],
            "text_excerpt": "Proof.",
        }
    ]

    attach_statement_location(
        statement,
        statement_span=LocatedSpan(source_span=(3, 18), document_span=(10, 25)),
        pdf_regions=pdf_regions,
        line_regions=line_regions,
    )
    attach_proof_location(
        statement,
        proof_span=LocatedSpan(source_span=(19, 32), document_span=(26, 39)),
        proof_pdf_regions=proof_pdf_regions,
        proof_line_regions=proof_line_regions,
    )

    assert statement["markdown_start_offset"] == 10
    assert statement["markdown_end_offset"] == 25
    assert statement["pdf_regions"] is pdf_regions
    assert statement["line_regions"] is line_regions
    assert statement["proof_markdown_start_offset"] == 26
    assert statement["proof_markdown_end_offset"] == 39
    assert statement["proof_pdf_regions"] is proof_pdf_regions
    assert statement["proof_line_regions"] is proof_line_regions
    assert "source_chunk" not in statement
    assert "source_offsets" not in statement
    assert "proof_source_offsets" not in statement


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

    chunks = build_markdown_chunks(markdown, limit=40)

    assert len(chunks) == 2
    assert chunks[0].start < chunks[0].end <= chunks[1].start < chunks[1].end
    assert markdown[chunks[0].start : chunks[0].end] == chunks[0].source_text
    assert markdown[chunks[1].start : chunks[1].end] == chunks[1].source_text


def test_build_markdown_chunks_does_not_repeat_section_heading_in_source_text() -> None:
    markdown = "## REFERENCES\n\n" + "\n\n".join(
        f"[{idx}] reference text number {idx} with enough words to force section splitting."
        for idx in range(1, 8)
    )

    chunks = build_markdown_chunks(markdown, limit=100)

    assert len(chunks) > 1
    assert chunks[1].source_text.startswith("[")
    assert chunks[1].start < chunks[1].end
    assert markdown[chunks[1].start : chunks[1].end] == chunks[1].source_text
    assert chunks[1].metadata["section_heading"] == "REFERENCES"


async def test_statement_pipeline_rejects_fixture_payload_missing_response() -> None:
    with pytest.raises(
        ExtractionPartPayloadError,
        match=r"chunk_001\.json.*payload\['response'\].*got missing",
    ):
        await run_statement_pipeline_async(
            document_id="doc",
            markdown_text="Theorem 1. Test.",
            layout_context=_pdf_backed_layout_context(
                document_id="doc",
                markdown_text="Theorem 1. Test.",
                ocr_blocks=[[_ocr_block(1, "Theorem 1. Test.")]],
            ),
            config=StatementPipelineConfig(),
            extraction_payloads=[{"source_file": "chunk_001.md"}],
        )


async def test_statement_pipeline_rejects_non_object_response_item_with_part_context() -> (
    None
):
    statement_text = "Theorem 1. Test."

    with pytest.raises(
        ExtractionPartPayloadError,
        match=r"chunk_001\.json response\[1\].*got str",
    ):
        await run_statement_pipeline_async(
            document_id="doc",
            markdown_text=statement_text,
            layout_context=_pdf_backed_layout_context(
                document_id="doc",
                markdown_text=statement_text,
                ocr_blocks=[[_ocr_block(1, statement_text)]],
            ),
            config=StatementPipelineConfig(),
            extraction_payloads=[
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[_statement_payload(statement=statement_text), "bad"],
                )
            ],
        )


def _extraction_part(payload: dict) -> ExtractionPart:
    return ExtractionPart(
        part_name="chunk_001.json",
        source_chunk_id="chunk_001",
        source_text="Theorem 1. Test.",
        source_start=0,
        source_end=len("Theorem 1. Test."),
        payload=payload,
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"index": None}, r"field 'index'.*non-boolean integer"),
        ({"index": True}, r"field 'index'.*non-boolean integer"),
        ({"part_file": None}, r"field 'part_file'.*string"),
        ({"part_statement_index": None}, r"field 'part_statement_index'.*integer"),
        ({"part_statement_index": False}, r"field 'part_statement_index'.*integer"),
        ({"part_file": "missing.json"}, r"unknown extraction part 'missing\.json'"),
    ],
)
def test_flatten_extraction_parts_rejects_malformed_flattened_metadata(
    monkeypatch,
    overrides: dict[str, object],
    message: str,
) -> None:
    statement = {
        **_statement_payload(statement="Theorem 1. Test."),
        "index": 0,
        "part_file": "chunk_001.json",
        "part_statement_index": 0,
    }
    for key, value in overrides.items():
        if value is None:
            statement.pop(key, None)
        else:
            statement[key] = value

    def fake_flatten_statement_payloads_strict(_payloads) -> FlattenedStatements:
        return FlattenedStatements(
            statements=[statement],
            processed=1,
            skipped=0,
            source_files=[],
            valid_part_names=["chunk_001.json"],
        )

    monkeypatch.setattr(
        region_enrichment_module,
        "flatten_statement_payloads_strict",
        fake_flatten_statement_payloads_strict,
    )

    with pytest.raises(ValueError, match=message):
        _flatten_extraction_parts(
            [
                _extraction_part(
                    _normalized_payload(
                        source_file="chunk_001.md",
                        response=[],
                    )
                )
            ]
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"index": None}, r"field 'index'.*non-boolean integer"),
        ({"index": True}, r"field 'index'.*non-boolean integer"),
        ({"statement": None}, r"field 'statement'.*string"),
        ({"statement": 123}, r"field 'statement'.*string"),
    ],
)
def test_attach_statement_regions_rejects_malformed_statement_contract(
    overrides: dict[str, object],
    message: str,
) -> None:
    statement = {**_statement_payload(statement="Theorem 1. Test."), "index": 0}
    for key, value in overrides.items():
        if value is None:
            statement.pop(key, None)
        else:
            statement[key] = value

    markdown = "Theorem 1. Test."
    layout_context = _pdf_backed_layout_context(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks=[[_ocr_block(1, markdown)]],
    )

    with pytest.raises(ValueError, match=message):
        _attach_statement_regions(
            [statement],
            document_markdown=markdown,
            statement_part_contexts={},
            layout_context=layout_context,
            config=EnrichmentConfig(),
        )


async def test_llm_extraction_passes_custom_provider_to_client(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _FakeClient:
        async def close(self) -> None:
            captured["closed"] = True

    def fake_get_client(**kwargs):
        captured["client_kwargs"] = kwargs
        return _FakeClient()

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        captured["request_model"] = model
        return {"raw": "completion"}

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.get_client", fake_get_client
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.normalize_extraction_completion",
        lambda path, completion: _normalized_payload(
            source_file=str(path), response=[]
        ),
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
            reasoning_effort="none",
            concurrency=1,
            delay_seconds=0,
            delay_after_request=0,
        ),
        markdown_text="Theorem 1. Test.",
        chunk_limit=30_000,
    )

    assert captured["client_kwargs"] == {
        "api_key": "frontend-key",
        "base_url": "https://api.z.ai/api/paas/v4/",
        "custom_llm_provider": "zai",
        "reasoning_effort": "none",
    }
    assert captured["request_model"] == "glm-5.1"
    assert captured["closed"] is True
    assert len(parts) == 1


async def test_llm_extraction_stores_successful_parts_before_later_failure(
    monkeypatch,
) -> None:
    stored: dict[str, dict] = {}

    class _FakeCache:
        async def load_parts(self, *, run_key, chunks):
            return {}

        async def clear_parts(self, *, run_key, chunks):
            return None

        async def store_part(self, *, run_key, chunk, payload):
            stored[chunk.chunk_id] = payload

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        if "Second" in content:
            raise RuntimeError("provider failed")
        return {"raw": content}

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.get_client",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.normalize_extraction_completion",
        lambda path, completion: _normalized_payload(
            source_file=str(path),
            response=[_statement_payload(statement=completion["raw"])],
        ),
    )

    chunks = [
        MarkdownChunk("chunk_001", "First chunk.", 0, 12, {}),
        MarkdownChunk("chunk_002", "Second chunk.", 13, 26, {}),
    ]

    try:
        await _run_llm_extraction(
            chunks,
            ExtractionConfig(
                api_key="key",
                base_url="https://example.test",
                concurrency=1,
                delay_seconds=0,
                delay_after_request=0,
            ),
            markdown_text="First chunk.\nSecond chunk.",
            chunk_limit=30_000,
            extraction_cache=_FakeCache(),
        )
    except RuntimeError as exc:
        assert str(exc) == "provider failed"
    else:
        raise AssertionError("Expected provider failure to be re-raised.")

    assert list(stored) == ["chunk_001"]
    assert stored["chunk_001"]["source_file"] == "chunk_001.md"


async def test_llm_extraction_skips_cached_parts(monkeypatch) -> None:
    calls: list[str] = []

    class _FakeCache:
        async def load_parts(self, *, run_key, chunks):
            return {
                "chunk_001": _normalized_payload(
                    source_file="chunk_001.md",
                    response=[_statement_payload(statement="cached")],
                )
            }

        async def clear_parts(self, *, run_key, chunks):
            return None

        async def store_part(self, *, run_key, chunk, payload):
            return None

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        calls.append(content)
        return {"raw": content}

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.get_client",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.normalize_extraction_completion",
        lambda path, completion: _normalized_payload(
            source_file=str(path),
            response=[_statement_payload(statement=completion["raw"])],
        ),
    )

    chunks = [
        MarkdownChunk("chunk_001", "First chunk.", 0, 12, {}),
        MarkdownChunk("chunk_002", "Second chunk.", 13, 26, {}),
    ]

    parts = await _run_llm_extraction(
        chunks,
        ExtractionConfig(
            api_key="key",
            base_url="https://example.test",
            concurrency=1,
            delay_seconds=0,
            delay_after_request=0,
        ),
        markdown_text="First chunk.\nSecond chunk.",
        chunk_limit=30_000,
        extraction_cache=_FakeCache(),
    )

    assert calls == ["Second chunk."]
    assert [part.payload["response"][0]["statement"] for part in parts] == [
        "cached",
        "Second chunk.",
    ]


async def test_llm_extraction_force_refresh_clears_cached_parts(monkeypatch) -> None:
    calls: list[str] = []
    cleared: list[list[str]] = []

    class _FakeCache:
        async def load_parts(self, *, run_key, chunks):
            raise AssertionError("force refresh should not load cached payloads")

        async def clear_parts(self, *, run_key, chunks):
            cleared.append([chunk.chunk_id for chunk in chunks])

        async def store_part(self, *, run_key, chunk, payload):
            return None

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        calls.append(content)
        return {"raw": content}

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.get_client",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.normalize_extraction_completion",
        lambda path, completion: _normalized_payload(
            source_file=str(path),
            response=[_statement_payload(statement=completion["raw"])],
        ),
    )

    chunks = [
        MarkdownChunk("chunk_001", "First chunk.", 0, 12, {}),
        MarkdownChunk("chunk_002", "Second chunk.", 13, 26, {}),
    ]

    parts = await _run_llm_extraction(
        chunks,
        ExtractionConfig(
            api_key="key",
            base_url="https://example.test",
            concurrency=1,
            delay_seconds=0,
            delay_after_request=0,
        ),
        markdown_text="First chunk.\nSecond chunk.",
        chunk_limit=30_000,
        extraction_cache=_FakeCache(),
        force_refresh=True,
    )

    assert cleared == [["chunk_001", "chunk_002"]]
    assert calls == ["First chunk.", "Second chunk."]
    assert [part.payload["response"][0]["statement"] for part in parts] == [
        "First chunk.",
        "Second chunk.",
    ]


def test_extraction_run_key_changes_when_cache_inputs_change() -> None:
    base_config = ExtractionConfig(
        provider="llm",
        custom_llm_provider="openrouter",
        model="model-a",
        base_url="https://provider.test/v1",
        reasoning_effort="low",
    )
    base_key = build_extraction_run_key(
        markdown_text="OCR text",
        chunk_limit=30_000,
        system_prompt="prompt",
        config=base_config,
    )

    variants = [
        {"markdown_text": "OCR text changed"},
        {"chunk_limit": 20_000},
        {"system_prompt": "prompt changed"},
        {"config": replace(base_config, model="model-b")},
        {"config": replace(base_config, custom_llm_provider="openai")},
        {"config": replace(base_config, base_url="https://other.test/v1")},
        {"config": replace(base_config, reasoning_effort="high")},
    ]

    for variant in variants:
        assert (
            build_extraction_run_key(
                markdown_text=variant.get("markdown_text", "OCR text"),
                chunk_limit=variant.get("chunk_limit", 30_000),
                system_prompt=variant.get("system_prompt", "prompt"),
                config=variant.get("config", base_config),
            )
            != base_key
        )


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
        _normalized_payload(
            source_file="chunk_001.md",
            response=[
                {
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1",
                    "inferred": False,
                    "statement": "Lemma 1. Every compact space is bounded.",
                    "proof": None,
                    "references": [],
                    "equations": [],
                },
                {
                    "type": "Theorem",
                    "author_label": "2",
                    "system_number": "2",
                    "inferred": False,
                    "statement": "Theorem 2. By Lemma 1, the claim follows.",
                    "proof": None,
                    "references": [
                        {
                            "raw": "Lemma 1",
                            "kind": "absolute",
                            "citation": None,
                            "target": "1",
                        },
                        {
                            "raw": "Lemma 3",
                            "kind": "absolute",
                            "citation": None,
                            "target": "3",
                        },
                        {
                            "raw": "Lemma 99",
                            "kind": "absolute",
                            "citation": None,
                            "target": "99",
                        },
                        {
                            "raw": "Injected out-of-range",
                            "kind": "semantic",
                            "citation": None,
                            "target": None,
                        },
                    ],
                    "equations": [],
                },
                {
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1b",
                    "inferred": False,
                    "statement": "Lemma 1. Every compact Hausdorff space is normal.",
                    "proof": None,
                    "references": [],
                    "equations": [],
                },
                {
                    "type": "Lemma",
                    "author_label": "3",
                    "system_number": "3",
                    "inferred": False,
                    "statement": "Lemma 3. Every finite cover has a subcover.",
                    "proof": None,
                    "references": [],
                    "equations": [],
                },
            ],
        )
    ]

    ocr_blocks = [[_ocr_block(1, markdown)]]
    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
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


async def test_statement_pipeline_keeps_resolved_references_and_regions() -> None:
    lemma_text = "Lemma 1. Every metric space is Hausdorff."
    theorem_text = "Theorem 2. By Lemma 1, the result follows."
    markdown = "\n\n".join(["# Section", lemma_text, theorem_text])
    extraction_payloads = [
        _normalized_payload(
            source_file="chunk_001.md",
            response=[
                {
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1",
                    "inferred": False,
                    "statement": lemma_text,
                    "proof": None,
                    "references": [],
                    "equations": [],
                },
                {
                    "type": "Theorem",
                    "author_label": "2",
                    "system_number": "2",
                    "inferred": False,
                    "statement": theorem_text,
                    "proof": None,
                    "references": [
                        {
                            "raw": "Lemma 1",
                            "kind": "absolute",
                            "citation": None,
                            "target": "1",
                        }
                    ],
                    "equations": [],
                },
            ],
        )
    ]

    ocr_blocks = [
        [
            _ocr_block(1, lemma_text, bbox_2d=[10, 10, 200, 30]),
            _ocr_block(2, theorem_text, bbox_2d=[10, 40, 200, 60]),
        ]
    ]
    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=extraction_payloads,
    )

    lemma, theorem = result["resolved_statements"]["statements"]
    ref = theorem["references"][0]

    assert ref["resolved_index"] == 0
    assert ref["resolution_method"] == "absolute_target_registry"
    assert ref["resolution_confidence"] == "high"
    assert lemma["used_by"] == [
        {
            "statement_index": 1,
            "references": [
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "resolved_type": "Lemma",
                    "resolution_method": "absolute_target_registry",
                    "resolution_confidence": "high",
                }
            ],
        }
    ]
    assert theorem["pdf_regions"]
    assert theorem["line_regions"] == []
    assert theorem["markdown_start_offset"] == markdown.index(theorem_text)
    assert theorem["markdown_end_offset"] == markdown.index(theorem_text) + len(
        theorem_text
    )
    for statement in (lemma, theorem):
        assert "part_file" not in statement
        assert "part_statement_index" not in statement
        assert "source_chunk" not in statement
        assert "source_offsets" not in statement
        assert "proof_source_offsets" not in statement


async def test_statement_pipeline_does_not_mutate_extraction_payload_objects() -> None:
    lemma_text = "Lemma 1. Every vector space has a zero vector."
    theorem_text = "Theorem 2. By Lemma 1, the claim follows."
    markdown = "\n\n".join([lemma_text, theorem_text])
    extraction_payloads = [
        _normalized_payload(
            source_file="chunk_001.md",
            response=[
                {
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1",
                    "inferred": False,
                    "statement": lemma_text,
                    "proof": None,
                    "references": [],
                    "equations": [],
                },
                {
                    "type": "Theorem",
                    "author_label": "2",
                    "system_number": "2",
                    "inferred": False,
                    "statement": theorem_text,
                    "proof": None,
                    "references": [
                        {
                            "raw": "Lemma 1",
                            "kind": "absolute",
                            "citation": None,
                            "target": "1",
                        }
                    ],
                    "equations": [],
                },
            ],
        )
    ]
    original_payloads = deepcopy(extraction_payloads)

    ocr_blocks = [[_ocr_block(1, markdown)]]
    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=extraction_payloads,
    )

    assert extraction_payloads == original_payloads
    resolved_theorem = result["resolved_statements"]["statements"][1]
    assert resolved_theorem["references"][0]["resolved_index"] == 0
    assert "pdf_regions" in resolved_theorem
    assert "programmatic_references" not in resolved_theorem
    assert "reference_audit" not in resolved_theorem


async def test_statement_pipeline_attaches_proof_offsets_from_same_part() -> None:
    statement_text = "Theorem 1. Every compact group is bounded."
    proof_text = "Proof. Choose any compatible metric and take its diameter."
    markdown = "\n\n".join(["# Section", proof_text, statement_text, proof_text])

    ocr_blocks = [
        [
            _ocr_block(0, proof_text, bbox_2d=[10, 0, 200, 8]),
            _ocr_block(1, statement_text, bbox_2d=[10, 10, 200, 30]),
            _ocr_block(2, proof_text, bbox_2d=[10, 40, 200, 60]),
        ]
    ]
    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(statement=statement_text, proof=proof_text)
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]
    statement_start = markdown.index(statement_text)
    proof_start = markdown.rindex(proof_text)

    assert statement["markdown_start_offset"] == statement_start
    assert statement["markdown_end_offset"] == statement_start + len(statement_text)
    assert statement["proof_markdown_start_offset"] == proof_start
    assert statement["proof_markdown_end_offset"] == proof_start + len(proof_text)
    assert statement["pdf_regions"]
    assert statement["proof_pdf_regions"]
    assert "source_chunk" not in statement
    assert "source_offsets" not in statement
    assert "proof_source_offsets" not in statement


async def test_statement_pipeline_rejects_statement_text_from_another_chunk() -> None:
    first_statement = "Lemma 1. The first chunk stays here."
    second_statement = "Theorem 2. This text belongs only to the second chunk."
    markdown = "\n\n".join(["# First", first_statement, "# Second", second_statement])
    chunk_limit = 70
    chunks = build_markdown_chunks(markdown, limit=chunk_limit)
    assert len(chunks) == 2
    assert second_statement not in chunks[0].source_text
    assert second_statement in chunks[1].source_text

    with pytest.raises(
        ExtractionSpanMismatchError,
        match=r"chunk_001\.json.*chunk_001.*statement.*appears in the document",
    ):
        ocr_blocks = [[_ocr_block(1, markdown)]]
        await run_statement_pipeline_async(
            document_id="doc",
            markdown_text=markdown,
            layout_context=_pdf_backed_layout_context(
                document_id="doc",
                markdown_text=markdown,
                ocr_blocks=ocr_blocks,
            ),
            config=StatementPipelineConfig(extraction_chunk_limit=chunk_limit),
            extraction_payloads=[
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[_statement_payload(statement=second_statement)],
                ),
                _normalized_payload(source_file="chunk_002.md", response=[]),
            ],
        )


async def test_statement_pipeline_rejects_proof_text_from_another_chunk() -> None:
    statement_text = "Lemma 1. The first chunk stays here."
    proof_text = "Proof. This proof belongs only to the second chunk."
    markdown = "\n\n".join(["# First", statement_text, "# Second", proof_text])
    chunk_limit = 70
    chunks = build_markdown_chunks(markdown, limit=chunk_limit)
    assert len(chunks) == 2
    assert proof_text not in chunks[0].source_text
    assert proof_text in chunks[1].source_text

    with pytest.raises(
        ExtractionSpanMismatchError,
        match=r"chunk_001\.json.*chunk_001.*proof.*appears in the document",
    ):
        ocr_blocks = [[_ocr_block(1, markdown)]]
        await run_statement_pipeline_async(
            document_id="doc",
            markdown_text=markdown,
            layout_context=_pdf_backed_layout_context(
                document_id="doc",
                markdown_text=markdown,
                ocr_blocks=ocr_blocks,
            ),
            config=StatementPipelineConfig(extraction_chunk_limit=chunk_limit),
            extraction_payloads=[
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[
                        _statement_payload(
                            statement=statement_text,
                            proof=proof_text,
                        )
                    ],
                ),
                _normalized_payload(source_file="chunk_002.md", response=[]),
            ],
        )


async def test_statement_pipeline_does_not_recover_partial_statement_across_chunks() -> (
    None
):
    prefix_text = "Lemma 1. " + " ".join(f"alpha{idx}" for idx in range(1, 31))
    suffix_text = " ".join(f"omega{idx}" for idx in range(1, 21)) + "."
    statement_text = "\n".join([prefix_text, suffix_text])
    markdown_lines = ["# First", prefix_text, "# Second", suffix_text]
    markdown = "\n".join(markdown_lines)
    chunk_limit = 250
    chunks = build_markdown_chunks(markdown, limit=chunk_limit)
    assert len(chunks) == 2
    assert prefix_text in chunks[0].source_text
    assert suffix_text not in chunks[0].source_text
    assert suffix_text in chunks[1].source_text
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(extraction_chunk_limit=chunk_limit),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=None,
                        statement_type="Lemma",
                    )
                ],
            ),
            _normalized_payload(source_file="chunk_002.md", response=[]),
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert result["enrichment"]["statement_span_counts"]["partial"] == 1
    assert statement["pdf_regions"] == []
    assert statement["line_regions"] == []


async def test_statement_pipeline_sets_empty_proof_metadata_without_proof() -> None:
    statement_text = "Lemma 1. Every finite group has an identity."
    markdown = "\n\n".join(["# Section", statement_text])
    ocr_blocks = [[_ocr_block(1, statement_text)]]

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[_statement_payload(statement=statement_text, proof=None)],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["proof_pdf_regions"] == []
    assert statement["proof_line_regions"] == []
    assert "source_chunk" not in statement
    assert "source_offsets" not in statement
    assert "proof_source_offsets" not in statement


async def test_statement_pipeline_leaves_unalignable_proof_metadata_empty() -> None:
    statement_text = "Proposition 1. Every idempotent map fixes its image."
    proof_text = "Proof. This proof was summarized and cannot be aligned."
    markdown = "\n\n".join(["# Section", statement_text, "A different proof is here."])
    ocr_blocks = [[_ocr_block(1, statement_text)]]

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Proposition",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == markdown.index(statement_text)
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["proof_pdf_regions"] == []
    assert statement["proof_line_regions"] == []
    assert "source_chunk" not in statement
    assert "source_offsets" not in statement
    assert "proof_source_offsets" not in statement


async def test_statement_pipeline_does_not_fallback_to_ocr_for_part_scoped_proof_miss() -> (
    None
):
    statement_text = "Proposition 2. Every projection is idempotent."
    proof_text = "Proof. Applying the projection twice gives the same result."
    markdown = "\n\n".join(["# Section", statement_text])
    ocr_blocks = [
        [
            _ocr_block(1, statement_text, bbox_2d=[10, 10, 200, 30]),
            _ocr_block(2, proof_text, bbox_2d=[10, 40, 200, 60]),
        ]
    ]

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(
            enrichment=EnrichmentConfig(highlight_max_block_span=1)
        ),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Proposition",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["proof_pdf_regions"] == []
    assert statement["proof_line_regions"] == []
    assert "source_chunk" not in statement
    assert "source_offsets" not in statement
    assert "proof_source_offsets" not in statement


async def test_statement_pipeline_does_not_attach_proof_regions_from_before_statement() -> (
    None
):
    statement_text = "Proposition 3. Every retract preserves fixed points."
    proof_text = "Proof. The retraction identity gives the fixed point relation."
    markdown = "\n\n".join(["# Section", proof_text, statement_text])
    statements = [
        _statement_payload(
            statement=statement_text,
            proof=proof_text,
            statement_type="Proposition",
        )
    ]
    statements[0]["index"] = 0
    layout_context = _pdf_backed_layout_context(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks=[
            [
                _ocr_block(1, proof_text, bbox_2d=[10, 10, 200, 30]),
                _ocr_block(2, statement_text, bbox_2d=[10, 40, 200, 60]),
            ]
        ],
    )

    _attach_statement_regions(
        statements,
        document_markdown=markdown,
        statement_part_contexts={},
        layout_context=layout_context,
        config=EnrichmentConfig(highlight_max_block_span=1),
    )

    statement = statements[0]

    assert statement["markdown_start_offset"] == markdown.index(statement_text)
    assert statement["markdown_end_offset"] == markdown.index(statement_text) + len(
        statement_text
    )
    assert statement["pdf_regions"]
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["proof_pdf_regions"] == []
    assert statement["proof_line_regions"] == []


async def test_statement_pipeline_resolves_proof_line_regions_separately() -> None:
    statement_text = "Theorem 1. The operator is bounded."
    proof_text = "Proof. Apply the uniform boundedness principle."
    markdown = "\n".join([statement_text, proof_text])
    pdf_bytes = _build_pdf([statement_text, proof_text])
    line_index = build_pdf_line_index(pdf_bytes)
    statement_line, proof_line = line_index.lines
    ocr_blocks = [
        [
            _ocr_block(
                1,
                statement_text,
                bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                    line_index,
                    statement_line.bbox_2d,
                    page_index=statement_line.page_index,
                ),
            ),
            _ocr_block(
                2,
                proof_text,
                bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                    line_index,
                    proof_line.bbox_2d,
                    page_index=proof_line.page_index,
                ),
            ),
        ]
    ]

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(pdf_bytes),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(statement=statement_text, proof=proof_text)
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]
    assert [
        region["global_line_index"] for region in statement["proof_line_regions"]
    ] == [1]


async def test_statement_pipeline_recovers_partial_statement_span_with_suffix_anchor() -> (
    None
):
    markdown_lines = [
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi be a non-empty word.",
        "(1) If alpha is empty, then alpha is a unit.",
        "(2) If alpha is not empty, then there exist blocks.",
        "(i) First block condition holds.",
        "(ii) Second block condition closes the statement.",
        "Proof. The proof starts here.",
    ]
    statement_text = "\n".join(
        [
            markdown_lines[0],
            markdown_lines[1],
            "(2) If alpha is not empty, then exist blocks.",
            markdown_lines[3],
            markdown_lines[4],
        ]
    )
    proof_text = markdown_lines[5]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert result["enrichment"]["statement_span_counts"]["partial"] == 1
    assert statement["pdf_regions"] == []
    assert statement["line_regions"] == []
    assert statement["proof"] == proof_text
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["proof_pdf_regions"] == []
    assert statement["proof_line_regions"] == []


async def test_statement_pipeline_recovers_prefix_fallback_with_latex_prime_drift() -> (
    None
):
    common_prefix = (
        "Definition 1.2. Let alpha beta gamma delta epsilon zeta eta theta iota "
        "kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi"
    )
    extracted_line = (
        common_prefix + r" and let \underline {{a}}^\prime define the filtered datum."
    )
    markdown_line = (
        common_prefix + r" and let \underline {{a}}^{\prime} define the filtered datum."
    )
    proof_text = "Proof. The proof starts here."
    markdown_lines = [markdown_line, proof_text]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=extracted_line,
                        proof=proof_text,
                        statement_type="Definition",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == len(markdown_line)
    assert result["enrichment"]["statement_span_counts"]["fuzzy"] == 1
    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]


async def test_statement_pipeline_recovers_prefix_fallback_with_tolerant_suffix_drift() -> (
    None
):
    prefix_line = (
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega be "
        "fixed."
    )
    middle_line = (
        "Assume that every admissible object satisfies the bounded filtration "
        "condition and the comparison map is injective."
    )
    extracted_suffix = (
        "The projective dimension pdim closes this final condition with many "
        "stable trailing words."
    )
    markdown_suffix = (
        "The projective dimension p dim closes this final condition with many "
        "stable trailing words."
    )
    proof_text = "Proof. The proof starts here."
    statement_text = "\n".join([prefix_line, middle_line, extracted_suffix])
    markdown_lines = [prefix_line, middle_line, markdown_suffix, proof_text]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(proof_text) - 1
    assert result["enrichment"]["statement_span_counts"]["fuzzy"] == 1
    assert [region["global_line_index"] for region in statement["line_regions"]] == [
        0,
        1,
        2,
    ]


async def test_statement_pipeline_tries_later_suffix_candidate_after_validation_failure() -> (
    None
):
    prefix_line = (
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega be "
        "fixed."
    )
    middle_line = (
        "Assume that every admissible object satisfies the bounded filtration "
        "condition and the comparison map is injective across all stable cases."
    )
    extracted_suffix = (
        "The projective dimension pdim closes this final condition with many "
        "stable trailing words."
    )
    markdown_suffix = (
        "The projective dimension p dim closes this final condition with many "
        "stable trailing words."
    )
    decoy_suffix = extracted_suffix
    proof_text = "Proof. The proof starts here."
    statement_text = "\n".join([prefix_line, middle_line, extracted_suffix])
    markdown_lines = [
        prefix_line,
        middle_line,
        markdown_suffix,
        decoy_suffix,
        proof_text,
    ]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(decoy_suffix) - 1
    assert result["enrichment"]["statement_span_counts"]["fuzzy"] == 1
    assert [region["global_line_index"] for region in statement["line_regions"]] == [
        0,
        1,
        2,
    ]


async def test_statement_pipeline_accepts_compact_whitespace_display_math_drift() -> (
    None
):
    statement_text = (
        "Lemma 1. Let alpha be nonzero. \\[ x = y \\] Then alpha equals beta."
    )
    markdown_lines = [
        "Lemma 1. Let alpha be nonzero.",
        r"\[",
        "x = y",
        r"\]",
        "Then alpha equals beta.",
        "Proof. The proof starts here.",
    ]
    proof_text = markdown_lines[-1]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(proof_text) - 1
    assert result["enrichment"]["statement_span_counts"]["compact_whitespace"] == 1


async def test_statement_pipeline_recovers_prefix_fallback_above_coverage_with_overlap() -> (
    None
):
    statement_tokens = [f"term{idx}" for idx in range(1, 31)]
    document_tokens = statement_tokens.copy()
    statement_tokens[24] = "alpha"
    document_tokens[24] = "\u03b1"
    statement_text = " ".join(statement_tokens)
    statement_line = " ".join(document_tokens)
    proof_text = "Proof. The proof starts here."
    markdown_lines = [statement_line, proof_text]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == len(statement_line)
    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]
    assert [
        region["global_line_index"] for region in statement["proof_line_regions"]
    ] == [1]


async def test_statement_pipeline_skips_tolerant_suffix_generation_after_exact_acceptance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix_line = (
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega be "
        "fixed."
    )
    extracted_middle = (
        "The calibrated object satisfies the bounded filtration condition and "
        "the comparison map remains injective for all stable cases."
    )
    markdown_middle = (
        "The calibrated object satisfies the bound filtraton condition and "
        "the comparison map remains injective for all stable cases."
    )
    suffix_line = (
        "The exact suffix anchor closes this final condition with many stable "
        "trailing words."
    )
    proof_text = "Proof. The proof starts here."
    statement_text = "\n".join([prefix_line, extracted_middle, suffix_line])
    markdown_lines = [prefix_line, markdown_middle, suffix_line, proof_text]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    def fail_tolerant_generation(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("tolerant suffix generation should be lazy")

    monkeypatch.setattr(
        statement_spans_module,
        "_tolerant_suffix_anchor_candidates",
        fail_tolerant_generation,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(proof_text) - 1
    assert result["enrichment"]["statement_span_counts"]["fuzzy"] == 1


async def test_statement_pipeline_clears_prefix_only_offsets_without_suffix_anchor() -> (
    None
):
    prefix_line = (
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon phi be fixed."
    )
    missing_suffix = "Final suffix anchor is absent from OCR markdown."
    statement_text = "\n".join([prefix_line, missing_suffix])
    markdown_lines = [prefix_line, "Proof. The proof starts here."]
    proof_text = markdown_lines[1]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert result["enrichment"]["statement_span_counts"]["partial"] == 1
    assert statement["pdf_regions"] == []
    assert statement["line_regions"] == []
    assert statement["proof"] == proof_text
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["proof_pdf_regions"] == []
    assert statement["proof_line_regions"] == []


async def test_statement_pipeline_rejects_far_away_tolerant_suffix_anchor() -> None:
    prefix_line = (
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega be "
        "fixed."
    )
    extracted_suffix = (
        "The projective dimension pdim closes this final condition with many "
        "stable trailing words."
    )
    markdown_suffix = (
        "The projective dimension p dim closes this final condition with many "
        "stable trailing words."
    )
    statement_text = "\n".join(
        [
            prefix_line,
            "A short middle condition belongs to the extracted statement.",
            extracted_suffix,
        ]
    )
    far_filler = [
        f"Unrelated paragraph {idx} keeps the attractive suffix far away."
        for idx in range(1, 35)
    ]
    markdown_lines = [prefix_line, *far_filler, markdown_suffix]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines], page_height=900.0)
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=None,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert result["enrichment"]["statement_span_counts"]["partial"] == 1
    assert statement["pdf_regions"] == []
    assert statement["line_regions"] == []


async def test_statement_pipeline_never_persists_tiny_prefix_for_long_statement() -> (
    None
):
    prefix_line = "Definition 1.2. Let mathcal E be a rank r bundle on X."
    long_tail = " ".join(f"condition{idx}" for idx in range(1, 230))
    statement_text = "\n\n".join(
        [
            prefix_line,
            "The following paragraphs are part of the definition.",
            long_tail,
        ]
    )
    markdown_lines = [prefix_line, "Proof. The proof starts here."]
    proof_text = markdown_lines[1]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Definition",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert len(statement_text) > 1600
    assert len(prefix_line) < 80
    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert result["enrichment"]["statement_span_counts"]["partial"] == 1
    assert statement["pdf_regions"] == []
    assert statement["line_regions"] == []


def test_exact_suffix_anchor_candidates_skip_non_extending_overlap_match() -> None:
    suffix = "taila tailb alpha tailc taild taile tailf tailg"
    document_markdown = f"{suffix} middle {suffix}"
    first_suffix_end = len(suffix)

    candidates = _exact_suffix_anchor_candidates(
        document_markdown=document_markdown,
        statement_text=suffix,
        search_start=0,
        search_end=len(document_markdown),
        min_anchor_end=first_suffix_end,
        expected_end=first_suffix_end,
    )

    assert candidates
    candidate = candidates[0]
    assert candidate.span == (
        document_markdown.index(suffix, first_suffix_end),
        len(document_markdown),
    )
    assert candidate.token_precision == 1.0
    assert candidate.token_recall == 1.0


def test_suffix_recovery_window_excludes_far_exact_suffix_candidate() -> None:
    prefix_line = "Lemma 1. " + " ".join(f"alpha{idx}" for idx in range(1, 31))
    middle_line = " ".join(f"beta{idx}" for idx in range(1, 21))
    suffix_line = " ".join(f"omega{idx}" for idx in range(1, 17))
    statement_text = "\n".join([prefix_line, middle_line, suffix_line])
    far_filler = [
        f"Unrelated paragraph {idx} keeps an exact suffix outside the search band."
        for idx in range(1, 45)
    ]
    document_markdown = "\n".join([prefix_line, *far_filler, suffix_line])

    recovery_window = _partial_statement_recovery_window(
        extraction_part=None,
        document_markdown=document_markdown,
        statement_text=statement_text,
        start=0,
        end=len(prefix_line),
        proof_start=None,
        next_statement_boundary=_NextStatementBoundary(
            has_later_statement=False,
            start=None,
        ),
    )

    assert recovery_window is not None
    assert document_markdown.index(suffix_line) > recovery_window.search_end
    assert (
        _exact_suffix_anchor_candidates(
            document_markdown=document_markdown,
            statement_text=statement_text,
            search_start=recovery_window.search_start,
            search_end=recovery_window.search_end,
            min_anchor_end=len(prefix_line),
            expected_end=recovery_window.expected_end,
        )
        == []
    )


async def test_statement_pipeline_rejects_partial_statement_infill_over_half_page() -> (
    None
):
    markdown_lines = [
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi be a non-empty word.",
        *[f"Filler condition {idx} occupies statement space." for idx in range(1, 11)],
        "Final suffix anchor closes the statement with enough trailing tokens.",
        "Proof. The proof starts here.",
    ]
    statement_text = "\n".join(
        [
            markdown_lines[0],
            "Filler condition 1 occupies summarized statement space.",
            *markdown_lines[2:-2],
            markdown_lines[-2],
        ]
    )
    proof_text = markdown_lines[-1]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines], y_starts=[36.0])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert statement["pdf_regions"] == []
    assert statement["line_regions"] == []


async def test_statement_pipeline_allows_cross_page_infill_under_half_page() -> None:
    first_page_lines = [
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi be a non-empty word.",
    ]
    second_page_lines = [
        "(1) If alpha is empty, then there exist units.",
        "Final suffix anchor closes the statement.",
        "Proof. The proof starts here.",
    ]
    page_lines = [first_page_lines, second_page_lines]
    statement_text = "\n".join(
        [
            first_page_lines[0],
            "(1) If alpha is empty, then exist units.",
            second_page_lines[1],
        ]
    )
    proof_text = second_page_lines[2]
    markdown = "\n".join([*first_page_lines, *second_page_lines])
    source_pdf = _build_pdf_pages(page_lines, y_starts=[330.0, 36.0])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=page_lines,
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(proof_text) - 1
    assert [region["global_line_index"] for region in statement["line_regions"]] == [
        0,
        1,
        2,
    ]


async def test_statement_pipeline_does_not_recover_past_next_statement_without_proof() -> (
    None
):
    markdown_lines = [
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi be a non-empty word.",
        "Theorem 2. Every compact space has a finite subcover.",
        "Final suffix anchor closes the statement with enough trailing tokens.",
    ]
    statement_text = "\n".join(
        [
            markdown_lines[0],
            markdown_lines[2],
        ]
    )
    next_statement_text = markdown_lines[1]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=None,
                        statement_type="Lemma",
                    ),
                    _statement_payload(
                        statement=next_statement_text,
                        proof=None,
                        statement_type="Theorem",
                    ),
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert statement["pdf_regions"] == []
    assert statement["line_regions"] == []


async def test_statement_pipeline_does_not_recover_when_next_statement_is_unlocated() -> (
    None
):
    markdown_lines = [
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi be a non-empty word.",
        "Theorem 2. Every compact space has a finite subcover.",
        "Final suffix anchor closes the statement with enough trailing tokens.",
    ]
    statement_text = "\n".join(
        [
            markdown_lines[0],
            markdown_lines[2],
        ]
    )
    next_statement_text = "Corollary 2. Every compact space has a finite subcover."
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=None,
                        statement_type="Lemma",
                    ),
                    _statement_payload(
                        statement=next_statement_text,
                        proof=None,
                        statement_type="Corollary",
                    ),
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert statement["pdf_regions"] == []
    assert statement["line_regions"] == []


async def test_statement_pipeline_recovers_without_located_proof_before_next_statement() -> (
    None
):
    markdown_lines = [
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi be a non-empty word.",
        "(1) If alpha is empty, then alpha is a unit.",
        "Final suffix anchor closes the statement with enough trailing tokens.",
        "Theorem 2. Every compact space has a finite subcover.",
    ]
    statement_text = "\n".join(
        [
            markdown_lines[0],
            "(1) If alpha is empty, then alpha is summarized.",
            markdown_lines[2],
        ]
    )
    next_statement_text = markdown_lines[3]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof="Proof. This proof text is not present.",
                        statement_type="Lemma",
                    ),
                    _statement_payload(
                        statement=next_statement_text,
                        proof=None,
                        statement_type="Theorem",
                    ),
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(next_statement_text) - 1
    assert [region["global_line_index"] for region in statement["line_regions"]] == [
        0,
        1,
        2,
    ]
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None


async def test_statement_pipeline_rejects_infill_across_blank_intermediate_page() -> (
    None
):
    first_page_lines = [
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi be a non-empty word.",
    ]
    blank_page_lines: list[str] = []
    third_page_lines = [
        "Final suffix anchor closes the statement with enough trailing tokens.",
        "Proof. The proof starts here.",
    ]
    page_lines = [first_page_lines, blank_page_lines, third_page_lines]
    statement_text = "\n".join(
        [
            first_page_lines[0],
            "An omitted condition is summarized here.",
            third_page_lines[0],
        ]
    )
    proof_text = third_page_lines[1]
    markdown = "\n".join([*first_page_lines, *blank_page_lines, *third_page_lines])
    source_pdf = _build_pdf_pages(page_lines, y_starts=[330.0, 36.0, 36.0])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=page_lines,
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    statement = result["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert statement["pdf_regions"] == []
    assert statement["line_regions"] == []
