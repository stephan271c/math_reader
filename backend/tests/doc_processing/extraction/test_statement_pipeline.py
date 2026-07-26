from __future__ import annotations

from collections.abc import Mapping
import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pymupdf
import pytest

import doc_processing.extraction.region_enrichment as region_enrichment_module
import doc_processing.extraction.statement_spans as statement_spans_module
from doc_processing.extraction.contracts import (
    EnrichmentConfig,
    ExtractionConfig,
    StatementPipelineConfig,
)
from doc_processing.extraction.chunks import MarkdownChunk, build_markdown_chunks
from doc_processing.extraction.extraction_runner import (
    _run_llm_extraction,
    _run_extraction_async,
    build_extraction_run_key,
)
from doc_processing.extraction.parts import (
    ExtractionPartPayloadError,
    FlattenedStatement,
)
from doc_processing.extraction.region_enrichment import (
    _attach_statement_regions,
    _pre_reconciliation_locations,
)
from doc_processing.extraction.statement_pipeline import (
    StatementPipelineResult,
    run_statement_pipeline,
    run_statement_pipeline_async,
)
from doc_processing.extraction.statement_spans import (
    ExtractionSpanMismatchError,
    LocatedSpan,
    _NextStatementBoundary,
    _exact_suffix_anchor_candidates,
    _partial_statement_recovery_window,
    build_next_statement_boundary_index,
)
from doc_processing.layout.bbox_index import (
    OcrTextBlock,
    OcrBlocksPayload,
    OcrPageBlocks,
)
from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    build_document_layout_context,
)
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.pdf_line_index import PdfLineIndex, build_pdf_line_index
from doc_processing.reconciliation import ReconciliationPolicy
from doc_processing.reconciliation.contracts import (
    RECONCILIATION_POLICY_VERSION,
)
from doc_processing.reconciliation.observability import (
    ProofDecisionCounts,
    ReconciliationObservabilitySummary,
    StatementDecisionCounts,
)
from doc_processing.references.tex_overlay import TexReferenceProjectionTotals
from doc_processing.tex_source.contracts import AuxCompilationResult
from doc_processing.tex_source.extraction import extract_tex_directory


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


def _empty_reconciliation_summary() -> ReconciliationObservabilitySummary:
    return ReconciliationObservabilitySummary(
        policy_version=RECONCILIATION_POLICY_VERSION,
        statement_counts=StatementDecisionCounts(0, 0, 0, 0, 0),
        proof_counts=ProofDecisionCounts(0, 0, 0, 0, 0, 0, 0, 0),
    )


def test_pipeline_result_serializes_one_typed_reconciliation_authority() -> None:
    summary = ReconciliationObservabilitySummary(
        policy_version=RECONCILIATION_POLICY_VERSION,
        statement_counts=StatementDecisionCounts(1, 2, 3, 4, 5),
        proof_counts=ProofDecisionCounts(6, 7, 8, 9, 10, 11, 12, 13),
        reference_projection_totals=TexReferenceProjectionTotals(
            14, 15, 16, 17, 18, 19, 20, 21
        ),
    )
    result = StatementPipelineResult.from_pipeline_data(
        chunking={"chunk_count": 1},
        extraction={"processed": 1},
        enrichment={
            "statements_total": 1,
            "reconciliation_totals": {"matched": 999},
            "reference_projection_totals": {"mentions_considered": 999},
        },
        resolved_statements={
            "statements": [],
            "summary": {"reconciliation": {"policy_version": "divergent"}},
        },
        reconciliation_summary=summary,
    )

    payload = result.to_payload()
    summary_payload = summary.to_payload()
    assert not isinstance(result, Mapping)
    with pytest.raises(TypeError):
        result["resolved_statements"]  # type: ignore[index]
    assert result.reconciliation_summary is summary
    assert result.resolved_statements["statements"] == []
    assert payload["resolved_statements"]["summary"]["reconciliation"] == (
        summary_payload
    )
    assert (
        payload["enrichment"]["reconciliation_totals"]
        == summary_payload["statement_counts"]
    )
    assert (
        payload["enrichment"]["reference_projection_totals"]
        == summary_payload["reference_projection_totals"]
    )
    assert json.loads(json.dumps(payload)) == payload

    payload["resolved_statements"]["summary"]["reconciliation"]["policy_version"] = (
        "mutated"
    )
    assert (
        result.to_payload()["resolved_statements"]["summary"]["reconciliation"]
        == summary_payload
    )
    assert result.reconciliation_summary.to_payload() == summary_payload

    with pytest.raises(TypeError, match="from_pipeline_data"):
        StatementPipelineResult(
            _payload=payload,
            reconciliation_summary=summary,
        )


def test_pre_reconciliation_rejects_bounded_location_as_canonical(
    monkeypatch,
) -> None:
    statement_text = (
        "Every bounded sequence in this complete metric space has a convergent "
        "subsequence with the stated limiting property."
    )
    prefix_span = (0, len(statement_text) - 1)

    monkeypatch.setattr(
        "doc_processing.extraction.region_enrichment.locate_statement_spans_joint",
        lambda *_args, **_kwargs: [
            LocatedSpan(
                source_span=prefix_span,
                document_span=prefix_span,
                location_method="bounded_one_sided",
                start_evidence="prefix_anchor",
                end_evidence="part_boundary",
            )
        ],
    )
    statement = FlattenedStatement.from_payload(
        {
            **_statement_payload(statement=statement_text),
            "index": 0,
            "part_file": "part.json",
            "part_statement_index": 0,
        }
    )

    locations = _pre_reconciliation_locations(
        [statement],
        statement_part_contexts={},
        document_markdown=statement_text,
    )

    assert locations == {0: None}


def test_indexed_next_statement_boundary_skips_unlocated_later_statement() -> None:
    statements: list[Mapping[str, object]] = [
        {"statement": "First statement"},
        {"statement": "Later statement"},
    ]
    spans = [
        LocatedSpan(
            source_span=None,
            document_span=(0, 15),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
        ),
        LocatedSpan(source_span=None, document_span=None),
    ]
    boundary_index = build_next_statement_boundary_index(
        statements=statements,
        statement_spans=spans,
    )

    boundary = boundary_index.after(
        0,
        start_at=15,
    )

    assert boundary.has_later_statement is False
    assert boundary.start is None


async def test_live_pipeline_classifies_admitted_statement_location_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statement_text = "Theorem 1. Every compact metric space is complete."
    calls = 0
    original = statement_spans_module.classify_statement_span_offsets

    def counting_classification(**kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return original(**kwargs)

    monkeypatch.setattr(
        statement_spans_module,
        "classify_statement_span_offsets",
        counting_classification,
    )

    await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=statement_text,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=statement_text,
            ocr_blocks=[[_ocr_block(0, statement_text)]],
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[_statement_payload(statement=statement_text)],
            )
        ],
    )

    assert calls == 1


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
) -> OcrTextBlock:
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


async def test_malformed_provider_payload_fails_before_cache_insertion(
    monkeypatch,
) -> None:
    cache_writes: list[str] = []
    malformed_statement = _statement_payload(statement="Theorem 1. Invalid.")
    del malformed_statement["inferred"]

    class _FakeCache:
        async def load_parts(self, *, run_key, chunks):
            return {}

        async def clear_parts(self, *, run_key, chunks):
            return None

        async def store_part(self, *, run_key, chunk, payload):
            cache_writes.append(chunk.chunk_id)

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        return {
            "model": "provider-model",
            "usage": {"prompt_tokens": 1, "completion_tokens": 2},
            "choices": [
                {
                    "message": {"content": json.dumps([malformed_statement])},
                    "finish_reason": "stop",
                }
            ],
        }

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.get_client",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )

    with pytest.raises(ValueError, match=r"Statement 0 keys mismatch"):
        await _run_llm_extraction(
            [MarkdownChunk("chunk_001", "Theorem 1. Invalid.", 0, 19, {})],
            ExtractionConfig(
                api_key="key",
                base_url="https://example.test",
                concurrency=1,
                delay_seconds=0,
                delay_after_request=0,
            ),
            markdown_text="Theorem 1. Invalid.",
            chunk_limit=30_000,
            extraction_cache=_FakeCache(),
        )

    assert cache_writes == []


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            _normalized_payload(source_file="chunk_001.md", response={}),
            r"payload\['response'\] must be a list; got dict",
        ),
        (
            _normalized_payload(source_file="chunk_001.md", response=["bad"]),
            r"response\[0\] must be an object; got str",
        ),
        (
            _normalized_payload(
                source_file="chunk_001.md",
                response=[{"type": "Theorem", "statement": "Missing fields."}],
            ),
            r"violates normalized extraction contract.*Statement 0 keys mismatch",
        ),
    ],
)
async def test_malformed_fixture_payload_fails_before_cache_use(
    payload,
    message: str,
) -> None:
    class _FailIfUsedCache:
        async def load_parts(self, *, run_key, chunks):
            raise AssertionError("fixture validation must happen before cache use")

        async def clear_parts(self, *, run_key, chunks):
            raise AssertionError("fixture validation must happen before cache use")

        async def store_part(self, *, run_key, chunk, payload):
            raise AssertionError("fixture validation must happen before cache use")

    with pytest.raises(ExtractionPartPayloadError, match=message):
        await _run_extraction_async(
            [MarkdownChunk("chunk_001", "Statement text.", 0, 15, {})],
            ExtractionConfig(),
            markdown_text="Statement text.",
            chunk_limit=30_000,
            extraction_payloads=[payload],
            extraction_cache=_FailIfUsedCache(),
        )


async def test_llm_extraction_resume_calls_provider_only_for_missing_parts(
    monkeypatch,
) -> None:
    stored: dict[str, dict] = {}
    provider_calls: list[str] = []
    second_chunk_attempts = 0

    class _FakeCache:
        async def load_parts(self, *, run_key, chunks):
            return dict(stored)

        async def clear_parts(self, *, run_key, chunks):
            return None

        async def store_part(self, *, run_key, chunk, payload):
            stored[chunk.chunk_id] = payload

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        nonlocal second_chunk_attempts
        provider_calls.append(content)
        if "Second" in content:
            second_chunk_attempts += 1
        if second_chunk_attempts == 1 and "Second" in content:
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

    assert provider_calls == ["First chunk.", "Second chunk.", "Second chunk."]
    assert [part.source_chunk_id for part in parts] == ["chunk_001", "chunk_002"]
    assert list(stored) == ["chunk_001", "chunk_002"]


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


async def test_changed_matcher_policy_reuses_llm_cache_and_reruns_enrichment(
    monkeypatch,
) -> None:
    markdown = "A cached theorem is reconciled under each matcher policy."
    cache_run_keys: list[object] = []
    enrichment_recovery_settings: list[bool] = []

    class _FakeCache:
        async def load_parts(self, *, run_key, chunks):
            cache_run_keys.append(run_key)
            return {
                chunks[0].chunk_id: _normalized_payload(
                    source_file=f"{chunks[0].chunk_id}.md",
                    response=[_statement_payload(statement=markdown)],
                )
            }

        async def clear_parts(self, *, run_key, chunks):
            raise AssertionError("cache must not be cleared")

        async def store_part(self, *, run_key, chunk, payload):
            raise AssertionError("cache hit must not be rewritten")

    def fake_run_enrichment(**kwargs):
        policy = kwargs["reconciliation_policy"]
        enrichment_recovery_settings.append(policy.automatic_recovery_enabled)
        return (
            {"statements": [], "summary": {}},
            {"automatic_recovery_enabled": policy.automatic_recovery_enabled},
            _empty_reconciliation_summary(),
        )

    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline.run_enrichment",
        fake_run_enrichment,
    )
    layout = _pdf_backed_layout_context(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks=[[_ocr_block(1, markdown)]],
    )
    for recovery_enabled in (False, True):
        await run_statement_pipeline_async(
            document_id="doc",
            markdown_text=markdown,
            layout_context=layout,
            config=StatementPipelineConfig(
                extraction=ExtractionConfig(api_key="test-api-key")
            ),
            extraction_cache=_FakeCache(),
            reconciliation_policy=ReconciliationPolicy(
                automatic_recovery_enabled=recovery_enabled
            ),
        )

    assert len(cache_run_keys) == 2
    assert cache_run_keys[0] == cache_run_keys[1]
    assert enrichment_recovery_settings == [False, True]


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

    payload = result.to_payload()
    statements = payload["resolved_statements"]["statements"]
    lemma_one, theorem, duplicate_lemma_one, lemma_three = statements

    assert lemma_one["used_by"] == []
    assert duplicate_lemma_one["used_by"] == [
        {
            "statement_index": 1,
            "references": [
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "resolved_type": "Lemma",
                    "resolution_method": "duplicate_nearest_offset",
                }
            ],
        }
    ]
    assert theorem["used_by"] == []
    assert lemma_three["used_by"] == [
        {
            "statement_index": 1,
            "references": [
                {
                    "raw": "Lemma 3",
                    "kind": "absolute",
                    "resolved_type": "Lemma",
                    "resolution_method": "exact_unique_author_label",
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
    assert theorem["references"][0]["resolution_method"] == "duplicate_nearest_offset"
    assert theorem["references"][1]["resolved_index"] == 3
    assert theorem["references"][2]["resolution_method"] == "not_found"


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

    payload = result.to_payload()
    lemma, theorem = payload["resolved_statements"]["statements"]
    ref = theorem["references"][0]

    assert ref["resolved_index"] == 0
    assert ref["resolution_method"] == "exact_unique_author_label"
    assert "resolution_confidence" not in ref
    assert lemma["used_by"] == [
        {
            "statement_index": 1,
            "references": [
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "resolved_type": "Lemma",
                    "resolution_method": "exact_unique_author_label",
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


def test_run_statement_pipeline_sync_forwards_layout_context_for_regions() -> None:
    statement_text = "Theorem 1. Every compact metric space is bounded."
    markdown = "\n\n".join(["# Section", statement_text])
    ocr_blocks = [[_ocr_block(1, statement_text, bbox_2d=[10, 10, 200, 30])]]

    result = run_statement_pipeline(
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

    payload = result.to_payload()
    statements = payload["resolved_statements"]["statements"]
    assert len(statements) == 1

    statement = statements[0]
    statement_start = markdown.index(statement_text)
    assert statement["statement"] == statement_text
    assert statement["markdown_start_offset"] == statement_start
    assert statement["markdown_end_offset"] == statement_start + len(statement_text)
    assert statement["pdf_regions"]
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["proof_pdf_regions"] == []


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
    payload = result.to_payload()
    resolved_theorem = payload["resolved_statements"]["statements"][1]
    assert resolved_theorem["references"][0]["resolved_index"] == 0
    assert "pdf_regions" in resolved_theorem
    assert "programmatic_references" not in resolved_theorem
    assert "reference_audit" not in resolved_theorem


async def test_statement_pipeline_attaches_proof_offsets_from_same_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    proof_location_calls = 0
    original_locate_proof = region_enrichment_module.locate_proof_span

    def counting_locate_proof(**kwargs):  # type: ignore[no-untyped-def]
        nonlocal proof_location_calls
        proof_location_calls += 1
        return original_locate_proof(**kwargs)

    monkeypatch.setattr(
        region_enrichment_module,
        "locate_proof_span",
        counting_locate_proof,
    )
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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]
    statement_start = markdown.index(statement_text)
    proof_start = markdown.rindex(proof_text)

    assert statement["markdown_start_offset"] == statement_start
    assert statement["markdown_end_offset"] == statement_start + len(statement_text)
    assert statement["proof_markdown_start_offset"] == proof_start
    assert statement["proof_markdown_end_offset"] == proof_start + len(proof_text)
    assert statement["pdf_regions"]
    assert statement["proof_pdf_regions"]
    assert proof_location_calls == 1
    assert "source_chunk" not in statement
    assert "source_offsets" not in statement
    assert "proof_source_offsets" not in statement


async def test_statement_pipeline_accepts_at_most_one_tex_proof_per_owner(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\begin{theorem}\label{main}Every compact group is bounded.\end{theorem}"
        r"\begin{proof}[Proof of Theorem~\ref{main}]First complete proof.\end{proof}"
        r"\begin{proof}[Proof of Theorem~\ref{main}]Second complete proof.\end{proof}",
        encoding="utf-8",
    )
    tex_result = extract_tex_directory(tmp_path)
    owner = tex_result.statements[0]
    first_proof, second_proof = tex_result.proof_candidates
    markdown = f"{owner.raw_tex}\n{first_proof.raw_tex}\n{second_proof.raw_tex}"

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[_statement_payload(statement=owner.raw_tex, proof=None)],
            )
        ],
        tex_result=tex_result,
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]
    proof_counts = payload["resolved_statements"]["summary"]["reconciliation"][
        "proof_counts"
    ]
    assert isinstance(result, StatementPipelineResult)
    assert (
        result.reconciliation_summary.to_payload()
        == payload["resolved_statements"]["summary"]["reconciliation"]
    )
    assert statement["proof"] == first_proof.raw_tex
    assert statement["proof"] != second_proof.raw_tex
    assert proof_counts["attached"] == 1
    assert proof_counts["abstained"] == 1


async def test_statement_pipeline_matches_aux_rendered_reference_body(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{lemma}{Lemma}
\newtheorem{theorem}{Theorem}
\begin{document}
\begin{lemma}\label{[lemma]}The auxiliary lemma.\end{lemma}
\begin{theorem}\label{owner}By Lemma~\ref{[lemma]}, the conclusion follows.\end{theorem}
\end{document}
""",
        encoding="utf-8",
    )

    def compile_aux(_source_root: Path) -> AuxCompilationResult:
        return AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"[lemma]": "4.2", "owner": "4.3"},
        )

    tex_result = extract_tex_directory(tmp_path, aux_compiler=compile_aux)
    raw_statements = tuple(statement.raw_tex for statement in tex_result.statements)
    rendered = "By Lemma 4.2, the conclusion follows."
    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=rendered,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=rendered,
            ocr_blocks=[[_ocr_block(0, rendered)]],
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[_statement_payload(statement=rendered)],
            )
        ],
        tex_result=tex_result,
    )

    payload = result.to_payload()
    summary = payload["resolved_statements"]["summary"]["reconciliation"]
    assert summary["statement_counts"]["matched"] == 1
    assert payload["resolved_statements"]["statements"][0]["statement"] == rendered
    assert (
        tuple(statement.raw_tex for statement in tex_result.statements)
        == raw_statements
    )


async def test_synthetic_proof_fixture_reuses_canonical_offsets_for_regions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_root = Path(__file__).parents[2] / "fixtures"
    fixture = json.loads(
        (fixture_root / "reconciliation" / "2012.40046_theorem3.json").read_text(
            encoding="utf-8"
        )
    )
    tex_result = extract_tex_directory(
        fixture_root / "research_statement_compatibility" / "2012.40046" / "source"
    )
    markdown = fixture["markdown"]

    def reject_proof_relocation(**_kwargs: object) -> LocatedSpan:
        raise AssertionError("region enrichment relocated a canonical proof span")

    monkeypatch.setattr(
        region_enrichment_module,
        "locate_proof_span",
        reject_proof_relocation,
    )

    result = await run_statement_pipeline_async(
        document_id="2012.40046",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="2012.40046",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="2012.40046-page-4.json",
                response=[fixture["extraction_statement"]],
            )
        ],
        tex_result=tex_result,
        reconciliation_policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )

    payload = result.to_payload()
    statements = payload["resolved_statements"]["statements"]
    proof_counts = payload["resolved_statements"]["summary"]["reconciliation"][
        "proof_counts"
    ]
    assert len(statements) == 1
    assert proof_counts["attached"] == 1
    assert proof_counts["already_complete"] == 0
    assert statements[0]["proof"] == markdown[slice(*fixture["proof_span"])]
    assert statements[0]["proof_markdown_start_offset"] == fixture["proof_span"][0]
    assert statements[0]["proof_markdown_end_offset"] == fixture["proof_span"][1]
    assert statements[0]["proof_pdf_regions"]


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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert payload["enrichment"]["statement_span_counts"]["partial"] == 1
    assert statement["pdf_regions"]
    assert statement["line_regions"]
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": False,
    }
    assert statement["statement_location"]["located_span"]["end"] <= chunks[0].end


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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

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


async def test_recovered_canonical_statement_location_is_authoritative_for_regions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statement_text = "Every compact group is bounded."
    heading = "Results"
    markdown = "\n".join([heading, statement_text])
    (tmp_path / "paper.tex").write_text(
        rf"\begin{{theorem}}{statement_text}\end{{theorem}}",
        encoding="utf-8",
    )
    tex_result = extract_tex_directory(tmp_path)
    source_pdf = _build_pdf([heading, statement_text])
    layout_context = build_document_layout_context(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks=_ocr_blocks_from_lines(
            page_lines=[[heading, statement_text]],
            source_pdf=source_pdf,
        ),
        pdf_line_index=build_pdf_line_index(source_pdf),
    )

    def reject_statement_relocation(
        requests: list[object], **_kwargs: object
    ) -> list[LocatedSpan]:
        if requests:
            raise AssertionError("region enrichment relocated a recovered statement")
        return []

    monkeypatch.setattr(
        region_enrichment_module,
        "locate_statement_spans_joint",
        reject_statement_relocation,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=layout_context,
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(source_file="chunk_001.md", response=[])
        ],
        tex_result=tex_result,
        reconciliation_policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]
    summary = payload["resolved_statements"]["summary"]["reconciliation"]
    statement_start = markdown.index(statement_text)

    assert summary["statement_counts"]["recovered"] == 1
    assert statement["statement_text_origin"] == "ocr"
    assert "fidelity" not in statement
    assert statement["markdown_start_offset"] == statement_start
    assert statement["markdown_end_offset"] == statement_start + len(statement_text)
    assert statement["pdf_regions"]
    assert [region["global_line_index"] for region in statement["line_regions"]] == [1]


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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]
    assert [
        region["global_line_index"] for region in statement["proof_line_regions"]
    ] == [1]


async def test_statement_pipeline_clears_offsets_for_partial_statement_match_with_untrusted_suffix() -> (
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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert payload["enrichment"]["statement_span_counts"]["mismatch"] == 1
    assert [region["global_line_index"] for region in statement["line_regions"]] == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": False,
    }
    assert statement["statement_location"]["content_validation"]["classification"] == (
        "over_wide"
    )
    assert statement["proof"] == proof_text
    assert statement["proof_markdown_start_offset"] == markdown.index(proof_text)
    assert statement["proof_markdown_end_offset"] == len(markdown)
    assert statement["proof_pdf_regions"]
    assert [
        region["global_line_index"] for region in statement["proof_line_regions"]
    ] == [5]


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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == len(markdown_line)
    assert payload["enrichment"]["statement_span_counts"]["fuzzy"] == 1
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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(proof_text) - 1
    assert payload["enrichment"]["statement_span_counts"]["fuzzy"] == 1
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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(decoy_suffix) - 1
    assert payload["enrichment"]["statement_span_counts"]["fuzzy"] == 1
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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(proof_text) - 1
    assert payload["enrichment"]["statement_span_counts"]["compact_whitespace"] == 1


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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == len(statement_line)
    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]
    assert [
        region["global_line_index"] for region in statement["proof_line_regions"]
    ] == [1]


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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert payload["enrichment"]["statement_span_counts"]["partial"] == 1
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": False,
    }
    assert statement["statement_location"]["located_span"]["end_evidence"] == (
        "proof_boundary"
    )
    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]
    assert statement["proof"] == proof_text
    assert statement["proof_markdown_start_offset"] == markdown.index(proof_text)
    assert statement["proof_markdown_end_offset"] == len(markdown)
    assert statement["proof_pdf_regions"]
    assert [
        region["global_line_index"] for region in statement["proof_line_regions"]
    ] == [1]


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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert payload["enrichment"]["statement_span_counts"]["mismatch"] == 1
    assert statement["statement_location"]["content_validation"]["classification"] == (
        "mismatch"
    )
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": False,
    }
    assert statement["statement_location"]["located_span"]["end"] < markdown.index(
        markdown_suffix
    )
    assert statement["line_regions"]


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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert len(statement_text) > 1600
    assert len(prefix_line) < 80
    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert payload["enrichment"]["statement_span_counts"]["partial"] == 1
    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": False,
    }
    assert statement["statement_location"]["located_span"]["location_method"] == (
        "weak_interval"
    )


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


def test_tolerant_suffix_candidate_limit_is_observable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        statement_spans_module,
        "_MAX_TOLERANT_SUFFIX_CANDIDATES",
        1,
    )
    statement = "alpha beta gamma delta epsilon zeta eta theta"
    document = f"{statement} {statement}"

    _candidates, truncated = statement_spans_module._tolerant_suffix_anchor_candidates(
        document_markdown=document,
        statement_text=statement,
        search_start=0,
        search_end=len(document),
        min_anchor_end=0,
        expected_end=len(statement),
    )

    assert truncated is True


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


async def test_statement_pipeline_marks_large_statement_extent_as_anomaly() -> None:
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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(proof_text) - 1
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": True,
    }
    assert statement["statement_location"]["located_span"]["location_method"] == (
        "aligned_two_sided"
    )
    assert statement["statement_location"]["located_span"]["anomalies"] == [
        "large_page_extent"
    ]
    assert len(statement["line_regions"]) == len(markdown_lines) - 1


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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]
    assert statement["statement_location"]["located_span"]["end"] < markdown.index(
        next_statement_text
    )
    assert statement["statement_location"]["located_span"]["end_evidence"] == (
        "next_statement"
    )
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": False,
    }


async def test_statement_pipeline_retains_location_when_next_statement_is_unlocated() -> (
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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert [region["global_line_index"] for region in statement["line_regions"]] == [
        0,
        1,
        2,
    ]
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": False,
    }
    unlocated = payload["resolved_statements"]["statements"][1]
    assert unlocated["statement_location"]["located_span"]["location_method"] == (
        "unlocated"
    )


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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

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

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert statement["pdf_regions"] == []
    assert statement["line_regions"] == []
