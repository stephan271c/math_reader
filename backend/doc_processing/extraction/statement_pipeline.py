from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import logging
from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any

from doc_processing.llm_io.jobs import load_prompt_file, run_llm_jobs
from doc_processing.llm_io.client_config import get_client
from doc_processing.llm_io.litellm_client import send_llm_request
from doc_processing.markdown.splitting import (
    parse_markdown_text,
    split_sections_to_chunks,
)
from doc_processing.extraction.normalization import normalize_extraction_completion
from doc_processing.extraction.parts import flatten_statement_payloads
from doc_processing.references.resolver import (
    build_equation_statement_registry,
    build_statement_registry,
    resolve_references,
)
from doc_processing.references.summary import build_reference_resolution_summary

from .contracts import (
    _DEFAULT_CHUNK_LIMIT,
    EnrichmentConfig,
    ExtractionConfig,
    StatementPipelineConfig,
)
from doc_processing.layout.document_layout import (
    DocumentLayoutContext,
    build_document_layout_context,
    resolve_span_regions,
)
from .statement_offsets import find_text_span

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], Awaitable[None] | None]


@dataclass(slots=True, frozen=True)
class MarkdownChunk:
    chunk_id: str
    source_text: str
    start: int
    end: int
    metadata: dict[str, Any]


@dataclass(slots=True, frozen=True)
class ExtractionPart:
    part_name: str
    source_chunk_id: str
    source_text: str
    source_start: int
    source_end: int
    payload: dict[str, Any]


@dataclass(slots=True, frozen=True)
class LocatedSpan:
    source_span: tuple[int, int] | None
    document_span: tuple[int, int] | None


def _build_markdown_chunks(
    markdown_text: str, *, limit: int = _DEFAULT_CHUNK_LIMIT
) -> list[MarkdownChunk]:
    if not markdown_text.strip():
        raise ValueError("OCR markdown output is empty.")

    sections = parse_markdown_text(markdown_text)
    split_chunks = split_sections_to_chunks(sections, limit=limit)
    chunks: list[MarkdownChunk] = []
    for idx, split_chunk in enumerate(split_chunks, start=1):
        if (
            markdown_text[split_chunk.source_start : split_chunk.source_end]
            != split_chunk.source_text
        ):
            raise ValueError(
                f"Extraction chunk {idx} source offsets do not match the source markdown."
            )
        chunk_id = f"chunk_{idx:03d}"
        chunks.append(
            MarkdownChunk(
                chunk_id=chunk_id,
                source_text=split_chunk.source_text,
                start=split_chunk.source_start,
                end=split_chunk.source_end,
                metadata=split_chunk.metadata,
            )
        )
    return chunks


async def _extract_markdown_chunk(
    *,
    client: Any,
    chunk: MarkdownChunk,
    system_prompt: str,
    model: str,
    idx: int,
    total: int,
) -> dict[str, Any]:
    logger.info("[%d/%d] Extracting statements from %s", idx, total, chunk.chunk_id)
    completion = await send_llm_request(client, chunk.source_text, system_prompt, model)
    payload = normalize_extraction_completion(Path(f"{chunk.chunk_id}.md"), completion)
    payload["source_file"] = f"{chunk.chunk_id}.md"
    return payload


async def _run_llm_extraction(
    chunks: list[MarkdownChunk],
    config: ExtractionConfig,
    *,
    progress_callback: ProgressCallback | None = None,
) -> list[ExtractionPart]:
    prompt_path = Path(config.prompt_file)
    system_prompt = load_prompt_file(prompt_path)

    client = get_client(
        api_key=config.api_key,
        base_url=config.base_url,
        custom_llm_provider=config.custom_llm_provider,
    )
    completed = 0
    progress_lock = asyncio.Lock()

    async def on_result(result) -> None:
        nonlocal completed
        if progress_callback is None or not result.succeeded:
            return
        async with progress_lock:
            completed += 1
            maybe_awaitable = progress_callback(completed, len(chunks))
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable

    try:
        results = await run_llm_jobs(
            chunks,
            lambda chunk, idx, total: _extract_markdown_chunk(
                client=client,
                chunk=chunk,
                system_prompt=system_prompt,
                model=config.model,
                idx=idx,
                total=total,
            ),
            concurrency=config.concurrency,
            delay_between_starts=config.delay_seconds,
            delay_after_success=config.delay_after_request,
            on_result=on_result if progress_callback is not None else None,
        )
    finally:
        await client.close()

    failures = [result for result in results if not result.succeeded]
    if failures:
        first_failure = failures[0]
        if first_failure.exception is not None:
            raise first_failure.exception
        raise RuntimeError(first_failure.error or "LLM extraction job failed")

    payloads: list[dict[str, Any]] = []
    for result in results:
        if result.value is None:
            raise RuntimeError("LLM extraction job returned no payload.")
        payloads.append(result.value)
    return [
        ExtractionPart(
            part_name=f"{chunk.chunk_id}.json",
            source_chunk_id=chunk.chunk_id,
            source_text=chunk.source_text,
            source_start=chunk.start,
            source_end=chunk.end,
            payload=payload,
        )
        for chunk, payload in zip(chunks, payloads, strict=True)
    ]


async def _run_extraction_async(
    chunks: list[MarkdownChunk],
    config: ExtractionConfig,
    *,
    extraction_payloads: list[dict[str, Any]] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], list[ExtractionPart]]:
    if extraction_payloads is not None:
        if len(extraction_payloads) != len(chunks):
            raise ValueError(
                "Fixture extraction payload count must match markdown chunk count."
            )
        return (
            {
                "provider": "fixture",
                "model": config.model,
                "prompt_file": str(config.prompt_file),
                "processed": len(extraction_payloads),
                "skipped": 0,
                "errors": 0,
            },
            [
                ExtractionPart(
                    part_name=f"{chunk.chunk_id}.json",
                    source_chunk_id=chunk.chunk_id,
                    source_text=chunk.source_text,
                    source_start=chunk.start,
                    source_end=chunk.end,
                    payload=payload,
                )
                for chunk, payload in zip(chunks, extraction_payloads, strict=True)
            ],
        )

    provider = config.provider.strip().lower()
    if provider not in {"llm", "litellm", "openrouter"}:
        raise ValueError(f"Unsupported extraction provider: {config.provider}")

    parts = await _run_llm_extraction(
        chunks,
        config,
        progress_callback=progress_callback,
    )
    return (
        {
            "provider": config.provider,
            "model": config.model,
            "prompt_file": str(config.prompt_file),
            "processed": len(parts),
            "skipped": 0,
            "errors": 0,
        },
        parts,
    )


def _flatten_extraction_parts(
    parts: list[ExtractionPart],
) -> tuple[list[dict[str, Any]], dict[str, ExtractionPart], int]:
    flattened = flatten_statement_payloads(
        (part.part_name, part.payload) for part in parts
    )
    parts_by_name = {part.part_name: part for part in parts}
    part_sources = {
        part_name: parts_by_name[part_name]
        for part_name in flattened.valid_part_names
        if part_name in parts_by_name
    }
    return flattened.statements, part_sources, flattened.skipped


def _offset_dict(span: tuple[int, int] | None) -> dict[str, int | None]:
    if span is None:
        return {"start": None, "end": None}
    return {"start": span[0], "end": span[1]}


def _optional_offset_dict(span: tuple[int, int] | None) -> dict[str, int] | None:
    if span is None:
        return None
    return {"start": span[0], "end": span[1]}


def _locate_text_span(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    text: str,
    source_start_at: int = 0,
    document_start_at: int = 0,
) -> LocatedSpan:
    if not text.strip():
        return LocatedSpan(source_span=None, document_span=None)

    source_span = (
        find_text_span(
            extraction_part.source_text,
            text,
            start_at=source_start_at,
        )
        if extraction_part is not None
        else None
    )
    if extraction_part is not None and source_span is not None:
        return LocatedSpan(
            source_span=source_span,
            document_span=(
                extraction_part.source_start + source_span[0],
                extraction_part.source_start + source_span[1],
            ),
        )

    document_span = (
        find_text_span(document_markdown, text, start_at=document_start_at)
        if document_markdown
        else None
    )
    return LocatedSpan(
        source_span=_source_span_from_document_span(extraction_part, document_span),
        document_span=document_span,
    )


def _source_span_from_document_span(
    extraction_part: ExtractionPart | None,
    document_span: tuple[int, int] | None,
) -> tuple[int, int] | None:
    if extraction_part is None or document_span is None:
        return None
    start, end = document_span
    if extraction_part.source_start <= start <= end <= extraction_part.source_end:
        return start - extraction_part.source_start, end - extraction_part.source_start
    return None


def _locate_statement_span(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    statement_text: str,
) -> LocatedSpan:
    return _locate_text_span(
        extraction_part=extraction_part,
        document_markdown=document_markdown,
        text=statement_text,
    )


def _locate_proof_span(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    proof_text: str,
    statement_span: LocatedSpan,
) -> LocatedSpan:
    return _locate_text_span(
        extraction_part=extraction_part,
        document_markdown=document_markdown,
        text=proof_text,
        source_start_at=(
            statement_span.source_span[1]
            if statement_span.source_span is not None
            else 0
        ),
        document_start_at=(
            statement_span.document_span[1]
            if statement_span.document_span is not None
            else 0
        ),
    )


def _span_regions(
    *,
    layout_context: DocumentLayoutContext,
    span: tuple[int, int] | None,
    fallback_text: str,
    config: EnrichmentConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    start = span[0] if span is not None else None
    end = span[1] if span is not None else None
    return resolve_span_regions(
        layout_context,
        start=start,
        end=end,
        fallback_text=fallback_text,
        max_block_span=config.highlight_max_block_span,
        topk=config.highlight_window_topk,
    )


def _text_regions(
    *,
    layout_context: DocumentLayoutContext,
    span: tuple[int, int] | None,
    text: str,
    config: EnrichmentConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not text.strip():
        return [], []
    return _span_regions(
        layout_context=layout_context,
        span=span,
        fallback_text=text,
        config=config,
    )


def _attach_statement_regions(
    statements: list[dict[str, Any]],
    *,
    document_markdown: str,
    part_sources: dict[str, ExtractionPart],
    layout_context: DocumentLayoutContext,
    config: EnrichmentConfig,
) -> int:
    highlighted_count = 0

    for statement in statements:
        part_file = statement.get("part_file")
        extraction_part = (
            part_sources.get(part_file) if isinstance(part_file, str) else None
        )
        statement_text = (
            statement.get("statement", "")
            if isinstance(statement.get("statement"), str)
            else ""
        )

        statement_span = _locate_statement_span(
            extraction_part=extraction_part,
            document_markdown=document_markdown,
            statement_text=statement_text,
        )

        highlight_regions, line_regions = _text_regions(
            layout_context=layout_context,
            span=statement_span.document_span,
            text=statement_text,
            config=config,
        )

        statement["source_chunk"] = (
            part_file.removesuffix(".json") if isinstance(part_file, str) else None
        )
        statement["source_offsets"] = _offset_dict(statement_span.source_span)
        statement["document_offsets"] = _offset_dict(statement_span.document_span)
        statement["highlight_regions"] = highlight_regions
        statement["line_regions"] = line_regions

        proof_text = statement.get("proof")
        proof_span = (
            _locate_proof_span(
                extraction_part=extraction_part,
                document_markdown=document_markdown,
                proof_text=proof_text,
                statement_span=statement_span,
            )
            if isinstance(proof_text, str) and proof_text.strip()
            else LocatedSpan(source_span=None, document_span=None)
        )
        if isinstance(proof_text, str):
            proof_highlight_regions, proof_line_regions = _text_regions(
                layout_context=layout_context,
                span=proof_span.document_span,
                text=proof_text,
                config=config,
            )
        else:
            proof_highlight_regions = []
            proof_line_regions = []

        statement["proof_source_offsets"] = _optional_offset_dict(
            proof_span.source_span
        )
        statement["proof_document_offsets"] = _optional_offset_dict(
            proof_span.document_span
        )
        statement["proof_highlight_regions"] = proof_highlight_regions
        statement["proof_line_regions"] = proof_line_regions

        if highlight_regions or line_regions:
            highlighted_count += 1

    return highlighted_count


def _run_enrichment(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any],
    source_pdf: bytes | None,
    parts: list[ExtractionPart],
    config: EnrichmentConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    statements, part_sources, parts_skipped = _flatten_extraction_parts(parts)
    registry = build_statement_registry(statements)
    equation_statement_registry = build_equation_statement_registry(statements)
    layout_context = build_document_layout_context(
        document_id=document_id,
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=source_pdf,
    )

    resolution_result = resolve_references(
        statements,
        registry,
        equation_statement_registry,
        bbox_index=layout_context.bbox_index,
        link_equation_bboxes=config.link_equation_bboxes,
        bbox_near_window=config.bbox_near_window,
        bbox_global_fallback=config.bbox_global_fallback,
        bbox_anchor_topk=config.bbox_anchor_topk,
    )
    highlighted_statements = _attach_statement_regions(
        statements,
        document_markdown=markdown_text,
        part_sources=part_sources,
        layout_context=layout_context,
        config=config,
    )
    result = {
        "statements": statements,
        "summary": build_reference_resolution_summary(
            stats=resolution_result.stats,
            statements_total=len(statements),
            bbox_index_loaded=bool(layout_context.bbox_index),
            extra_fields={
                "document_id": document_id,
                "parts_processed": len(parts) - parts_skipped,
                "parts_skipped": parts_skipped,
            },
        ),
    }
    details = {
        "statements_total": len(result.get("statements", [])),
        "highlighted_statements": highlighted_statements,
    }
    return result, details


async def run_statement_pipeline_async(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any],
    source_pdf: bytes | None = None,
    config: StatementPipelineConfig,
    extraction_payloads: list[dict[str, Any]] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    chunks = _build_markdown_chunks(markdown_text, limit=config.extraction_chunk_limit)
    chunking = {
        "limit": config.extraction_chunk_limit,
        "chunk_count": len(chunks),
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "char_count": len(chunk.source_text),
                "source_offsets": {"start": chunk.start, "end": chunk.end},
                "metadata": chunk.metadata,
            }
            for chunk in chunks
        ],
    }
    if progress_callback is not None:
        try:
            maybe_awaitable = progress_callback(0, len(chunks))
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable
        except Exception:  # noqa: BLE001
            logger.exception("Statement extraction progress callback failed.")

    extraction, parts = await _run_extraction_async(
        chunks,
        config.extraction,
        extraction_payloads=extraction_payloads,
        progress_callback=progress_callback,
    )
    resolved_statements, enrichment = _run_enrichment(
        document_id=document_id,
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=source_pdf,
        parts=parts,
        config=config.enrichment,
    )
    return {
        "chunking": chunking,
        "extraction": extraction,
        "enrichment": enrichment,
        "resolved_statements": resolved_statements,
    }


def run_statement_pipeline(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any],
    source_pdf: bytes | None = None,
    config: StatementPipelineConfig,
    extraction_payloads: list[dict[str, Any]] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    return asyncio.run(
        run_statement_pipeline_async(
            document_id=document_id,
            markdown_text=markdown_text,
            ocr_blocks=ocr_blocks,
            source_pdf=source_pdf,
            config=config,
            extraction_payloads=extraction_payloads,
            progress_callback=progress_callback,
        )
    )
