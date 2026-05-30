from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
import hashlib
import json
import logging
from dataclasses import dataclass
import inspect
from pathlib import Path
from statistics import median
from typing import Any, Protocol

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
from doc_processing.layout.pdf_line_index import normalize_geometry_match_text
from doc_processing.matching.tokens import (
    find_token_sequence_matches,
    normalize_tokens_with_spans,
    token_values,
)
from .statement_offsets import find_text_span, find_text_span_match

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], Awaitable[None] | None]
EXTRACTION_CACHE_SCHEMA_VERSION = 1

_PARTIAL_STATEMENT_TOKEN_COVERAGE = 0.70
_SUFFIX_ANCHOR_TOKEN_COUNTS = (16, 12, 8)
_MAX_STATEMENT_INFILL_PAGE_RATIO = 0.50


@dataclass(slots=True, frozen=True)
class MarkdownChunk:
    chunk_id: str
    source_text: str
    start: int
    end: int
    metadata: dict[str, Any]


class StatementExtractionCache(Protocol):
    async def load_parts(
        self,
        *,
        run_key: str,
        chunks: list[MarkdownChunk],
    ) -> Mapping[str, dict[str, Any]]: ...

    async def clear_parts(
        self,
        *,
        run_key: str,
        chunks: list[MarkdownChunk],
    ) -> None: ...

    async def store_part(
        self,
        *,
        run_key: str,
        chunk: MarkdownChunk,
        payload: dict[str, Any],
    ) -> None: ...


@dataclass(slots=True, frozen=True)
class _NextStatementBoundary:
    has_later_statement: bool
    start: int | None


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
    is_prefix_fallback: bool = False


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


def extraction_source_text_sha256(source_text: str) -> str:
    return hashlib.sha256(source_text.encode("utf-8")).hexdigest()


def _canonical_json_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_extraction_run_key(
    *,
    markdown_text: str,
    chunk_limit: int,
    system_prompt: str,
    config: ExtractionConfig,
) -> str:
    return _canonical_json_sha256(
        {
            "schema_version": EXTRACTION_CACHE_SCHEMA_VERSION,
            "ocr_markdown_sha256": extraction_source_text_sha256(markdown_text),
            "chunk_limit": chunk_limit,
            "prompt_sha256": extraction_source_text_sha256(system_prompt),
            "provider": config.provider,
            "custom_llm_provider": config.custom_llm_provider,
            "model": config.model,
            "base_url": config.base_url,
            "reasoning_effort": config.reasoning_effort,
        }
    )


async def _extract_markdown_chunk(
    *,
    client: Any,
    chunk: MarkdownChunk,
    system_prompt: str,
    model: str,
    idx: int,
    total: int,
    extraction_cache: StatementExtractionCache | None = None,
    run_key: str | None = None,
) -> dict[str, Any]:
    logger.info("[%d/%d] Extracting statements from %s", idx, total, chunk.chunk_id)
    completion = await send_llm_request(client, chunk.source_text, system_prompt, model)
    payload = normalize_extraction_completion(Path(f"{chunk.chunk_id}.md"), completion)
    payload["source_file"] = f"{chunk.chunk_id}.md"
    if extraction_cache is not None and run_key is not None:
        await extraction_cache.store_part(
            run_key=run_key,
            chunk=chunk,
            payload=payload,
        )
    return payload


async def _run_llm_extraction(
    chunks: list[MarkdownChunk],
    config: ExtractionConfig,
    *,
    markdown_text: str,
    chunk_limit: int,
    extraction_cache: StatementExtractionCache | None = None,
    force_refresh: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> list[ExtractionPart]:
    prompt_path = Path(config.prompt_file)
    system_prompt = load_prompt_file(prompt_path)
    run_key = build_extraction_run_key(
        markdown_text=markdown_text,
        chunk_limit=chunk_limit,
        system_prompt=system_prompt,
        config=config,
    )
    cached_payloads: Mapping[str, dict[str, Any]] = {}
    if extraction_cache is not None:
        if force_refresh:
            await extraction_cache.clear_parts(run_key=run_key, chunks=chunks)
        else:
            cached_payloads = await extraction_cache.load_parts(
                run_key=run_key,
                chunks=chunks,
            )
    cached_count = len(cached_payloads)

    client = get_client(
        api_key=config.api_key,
        base_url=config.base_url,
        custom_llm_provider=config.custom_llm_provider,
        reasoning_effort=config.reasoning_effort,
    )
    completed = cached_count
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

    if cached_count and progress_callback is not None:
        try:
            maybe_awaitable = progress_callback(cached_count, len(chunks))
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable
        except Exception:  # noqa: BLE001
            logger.exception("Statement extraction progress callback failed.")

    chunks_to_extract = [
        chunk for chunk in chunks if chunk.chunk_id not in cached_payloads
    ]

    try:
        results = await run_llm_jobs(
            chunks_to_extract,
            lambda chunk, idx, total: _extract_markdown_chunk(
                client=client,
                chunk=chunk,
                system_prompt=system_prompt,
                model=config.model,
                idx=idx,
                total=total,
                extraction_cache=extraction_cache,
                run_key=run_key,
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

    new_payloads_by_chunk_id: dict[str, dict[str, Any]] = {}
    for result in results:
        if result.value is None:
            raise RuntimeError("LLM extraction job returned no payload.")
        new_payloads_by_chunk_id[result.item.chunk_id] = result.value

    payloads: list[dict[str, Any]] = []
    for chunk in chunks:
        payload = cached_payloads.get(chunk.chunk_id)
        if payload is None:
            payload = new_payloads_by_chunk_id.get(chunk.chunk_id)
        if payload is None:
            raise RuntimeError(
                f"LLM extraction job returned no payload for {chunk.chunk_id}."
            )
        payloads.append(payload)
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
    markdown_text: str,
    chunk_limit: int,
    extraction_payloads: list[dict[str, Any]] | None = None,
    extraction_cache: StatementExtractionCache | None = None,
    force_refresh: bool = False,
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
        markdown_text=markdown_text,
        chunk_limit=chunk_limit,
        extraction_cache=extraction_cache,
        force_refresh=force_refresh,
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

    source_match = (
        find_text_span_match(
            extraction_part.source_text,
            text,
            start_at=source_start_at,
        )
        if extraction_part is not None
        else None
    )
    if extraction_part is not None and source_match is not None:
        source_span = source_match.span
        return LocatedSpan(
            source_span=source_span,
            document_span=(
                extraction_part.source_start + source_span[0],
                extraction_part.source_start + source_span[1],
            ),
            is_prefix_fallback=source_match.is_prefix_fallback,
        )

    document_match = (
        find_text_span_match(document_markdown, text, start_at=document_start_at)
        if document_markdown
        else None
    )
    document_span = document_match.span if document_match is not None else None
    return LocatedSpan(
        source_span=_source_span_from_document_span(extraction_part, document_span),
        document_span=document_span,
        is_prefix_fallback=(
            document_match.is_prefix_fallback if document_match is not None else False
        ),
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


def _located_span_from_document_span(
    extraction_part: ExtractionPart | None,
    document_span: tuple[int, int] | None,
) -> LocatedSpan:
    return LocatedSpan(
        source_span=_source_span_from_document_span(extraction_part, document_span),
        document_span=document_span,
    )


def _normalized_token_values(text: str) -> list[str]:
    return token_values(
        normalize_tokens_with_spans(text, normalize_geometry_match_text)
    )


def _is_partial_statement_span(
    *,
    document_markdown: str,
    statement_text: str,
    statement_span: LocatedSpan,
) -> bool:
    document_span = statement_span.document_span
    if document_span is None:
        return False

    start, end = document_span
    if not (0 <= start < end <= len(document_markdown)):
        return False

    if statement_span.is_prefix_fallback:
        return True

    statement_tokens = _normalized_token_values(statement_text)
    if not statement_tokens:
        return False

    matched_tokens = _normalized_token_values(document_markdown[start:end])
    coverage = len(matched_tokens) / len(statement_tokens)
    return coverage < _PARTIAL_STATEMENT_TOKEN_COVERAGE


def _overlapped_suffix_search_start(
    *,
    document_markdown: str,
    span_start: int,
    span_end: int,
) -> int:
    if span_start >= span_end:
        return span_end

    matched_tokens = normalize_tokens_with_spans(
        document_markdown[span_start:span_end],
        normalize_geometry_match_text,
    )
    overlap_count = max(_SUFFIX_ANCHOR_TOKEN_COUNTS) - 1
    if not matched_tokens or len(matched_tokens) <= overlap_count:
        return span_start

    return span_start + matched_tokens[-overlap_count].raw_start


def _suffix_anchor_span(
    *,
    document_markdown: str,
    statement_text: str,
    search_start: int,
    search_end: int,
    min_anchor_end: int,
) -> tuple[int, int] | None:
    if search_start >= search_end:
        return None

    statement_tokens = normalize_tokens_with_spans(
        statement_text,
        normalize_geometry_match_text,
    )
    statement_values = token_values(statement_tokens)
    if len(statement_values) < min(_SUFFIX_ANCHOR_TOKEN_COUNTS):
        return None

    haystack = document_markdown[search_start:search_end]
    haystack_tokens = normalize_tokens_with_spans(
        haystack,
        normalize_geometry_match_text,
    )
    haystack_values = token_values(haystack_tokens)
    if not haystack_values:
        return None

    for count in _SUFFIX_ANCHOR_TOKEN_COUNTS:
        if len(statement_values) < count:
            continue
        suffix = statement_values[-count:]
        matches = find_token_sequence_matches(haystack_values, suffix)
        if not matches:
            continue
        for token_start, token_end in matches:
            anchor_end = search_start + haystack_tokens[token_end - 1].raw_end
            if anchor_end <= min_anchor_end:
                continue
            return (
                search_start + haystack_tokens[token_start].raw_start,
                anchor_end,
            )

    return None


def _bbox_2d(region: dict[str, Any]) -> tuple[float, float, float, float] | None:
    bbox = region.get("bbox_2d")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    values: list[float] = []
    for value in bbox:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return None
        values.append(float(value))
    return values[0], values[1], values[2], values[3]


def _page_heights_by_index(pdf_line_index: dict[str, Any] | None) -> dict[int, float]:
    if not isinstance(pdf_line_index, dict):
        return {}

    heights: dict[int, float] = {}
    for page in pdf_line_index.get("pages", []):
        if not isinstance(page, dict):
            continue
        page_index = page.get("page_index")
        height = page.get("height")
        if (
            isinstance(page_index, int)
            and isinstance(height, (int, float))
            and not isinstance(height, bool)
            and height > 0
        ):
            heights[page_index] = float(height)
    return heights


def _line_region_page_bounds(
    *,
    line_regions: list[dict[str, Any]],
    page_heights: dict[int, float],
) -> dict[int, tuple[float, float]] | None:
    page_bounds: dict[int, tuple[float, float]] = {}
    for region in line_regions:
        page_index = region.get("page_index")
        if not isinstance(page_index, int) or page_index not in page_heights:
            return None
        bbox = _bbox_2d(region)
        if bbox is None:
            return None
        _x0, y0, _x1, y1 = bbox
        top = min(y0, y1)
        bottom = max(y0, y1)
        current = page_bounds.get(page_index)
        if current is None:
            page_bounds[page_index] = (top, bottom)
        else:
            page_bounds[page_index] = (min(current[0], top), max(current[1], bottom))

    if not page_bounds:
        return None
    return page_bounds


def _line_region_extent(
    *,
    line_regions: list[dict[str, Any]],
    page_heights: dict[int, float],
) -> float | None:
    page_bounds = _line_region_page_bounds(
        line_regions=line_regions,
        page_heights=page_heights,
    )
    if page_bounds is None:
        return None

    pages = sorted(page_bounds)
    if len(pages) == 1:
        top, bottom = page_bounds[pages[0]]
        return max(0.0, bottom - top)

    extent = 0.0
    first_page = pages[0]
    last_page = pages[-1]
    first_top, _first_bottom = page_bounds[first_page]
    _last_top, last_bottom = page_bounds[last_page]
    extent += max(0.0, page_heights[first_page] - first_top)
    extent += max(0.0, last_bottom)
    for page_index in range(first_page + 1, last_page):
        if page_index not in page_heights:
            return None
        extent += page_heights[page_index]
    return extent


def _line_regions_within_half_page(
    *,
    layout_context: DocumentLayoutContext,
    line_regions: list[dict[str, Any]],
) -> bool:
    page_heights = _page_heights_by_index(layout_context.region_resolver.pdf_line_index)
    if not page_heights:
        return False

    extent = _line_region_extent(line_regions=line_regions, page_heights=page_heights)
    if extent is None:
        return False

    page_height = median(page_heights.values())
    return extent <= page_height * _MAX_STATEMENT_INFILL_PAGE_RATIO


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


def _next_statement_boundary_after(
    *,
    statements: list[dict[str, Any]],
    current_index: int,
    document_markdown: str,
    start_at: int | None,
) -> _NextStatementBoundary:
    if start_at is None:
        return _NextStatementBoundary(has_later_statement=False, start=None)

    for candidate in statements[current_index + 1 :]:
        candidate_text = candidate.get("statement")
        if not isinstance(candidate_text, str) or not candidate_text.strip():
            continue
        candidate_span = find_text_span(
            document_markdown,
            candidate_text,
            start_at=start_at,
        )
        if candidate_span is None:
            return _NextStatementBoundary(has_later_statement=True, start=None)
        candidate_start, _candidate_end = candidate_span
        if candidate_start < start_at:
            return _NextStatementBoundary(has_later_statement=True, start=None)
        return _NextStatementBoundary(
            has_later_statement=True,
            start=candidate_start,
        )

    return _NextStatementBoundary(has_later_statement=False, start=None)


def _recover_partial_statement_span(
    *,
    extraction_part: ExtractionPart | None,
    document_markdown: str,
    statement_text: str,
    statement_span: LocatedSpan,
    proof_span: LocatedSpan,
    next_statement_boundary: _NextStatementBoundary,
    layout_context: DocumentLayoutContext,
) -> LocatedSpan:
    document_span = statement_span.document_span
    if not _is_partial_statement_span(
        document_markdown=document_markdown,
        statement_text=statement_text,
        statement_span=statement_span,
    ):
        return statement_span

    assert document_span is not None
    start, end = document_span
    proof_start = (
        proof_span.document_span[0] if proof_span.document_span is not None else None
    )
    if (
        next_statement_boundary.has_later_statement
        and next_statement_boundary.start is None
    ):
        return statement_span

    search_boundaries: list[int] = []
    if proof_start is not None:
        search_boundaries.append(proof_start)
    if next_statement_boundary.start is not None:
        search_boundaries.append(next_statement_boundary.start)
    search_end = min(search_boundaries) if search_boundaries else len(document_markdown)
    if end >= search_end:
        return statement_span

    search_start = _overlapped_suffix_search_start(
        document_markdown=document_markdown,
        span_start=start,
        span_end=end,
    )
    anchor_span = _suffix_anchor_span(
        document_markdown=document_markdown,
        statement_text=statement_text,
        search_start=search_start,
        search_end=search_end,
        min_anchor_end=end,
    )
    if anchor_span is None:
        return statement_span

    _anchor_start, anchor_end = anchor_span
    if proof_start is not None and anchor_end > proof_start:
        return statement_span
    if (
        next_statement_boundary.start is not None
        and anchor_end > next_statement_boundary.start
    ):
        return statement_span
    if anchor_end <= end:
        return statement_span

    candidate_span = (start, anchor_end)
    candidate_line_regions = layout_context.region_resolver.line_regions_for_span(
        start,
        anchor_end,
        fallback_text=document_markdown[start:anchor_end],
    )
    if not _line_regions_within_half_page(
        layout_context=layout_context,
        line_regions=candidate_line_regions,
    ):
        return statement_span

    return _located_span_from_document_span(extraction_part, candidate_span)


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

    for statement_index, statement in enumerate(statements):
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
        next_statement_boundary = _next_statement_boundary_after(
            statements=statements,
            current_index=statement_index,
            document_markdown=document_markdown,
            start_at=(
                statement_span.document_span[1]
                if statement_span.document_span is not None
                else None
            ),
        )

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

        statement_span = _recover_partial_statement_span(
            extraction_part=extraction_part,
            document_markdown=document_markdown,
            statement_text=statement_text,
            statement_span=statement_span,
            proof_span=proof_span,
            next_statement_boundary=next_statement_boundary,
            layout_context=layout_context,
        )

        if isinstance(proof_text, str) and proof_text.strip():
            proof_span = _locate_proof_span(
                extraction_part=extraction_part,
                document_markdown=document_markdown,
                proof_text=proof_text,
                statement_span=statement_span,
            )

        pdf_regions, line_regions = _text_regions(
            layout_context=layout_context,
            span=statement_span.document_span,
            text=statement_text,
            config=config,
        )

        statement["source_chunk"] = (
            part_file.removesuffix(".json") if isinstance(part_file, str) else None
        )
        statement["source_offsets"] = _offset_dict(statement_span.source_span)
        statement["markdown_start_offset"] = (
            statement_span.document_span[0]
            if statement_span.document_span is not None
            else None
        )
        statement["markdown_end_offset"] = (
            statement_span.document_span[1]
            if statement_span.document_span is not None
            else None
        )
        statement["pdf_regions"] = pdf_regions
        statement["line_regions"] = line_regions

        if isinstance(proof_text, str):
            proof_pdf_regions, proof_line_regions = _text_regions(
                layout_context=layout_context,
                span=proof_span.document_span,
                text=proof_text,
                config=config,
            )
        else:
            proof_pdf_regions = []
            proof_line_regions = []

        statement["proof_source_offsets"] = _optional_offset_dict(
            proof_span.source_span
        )
        statement["proof_markdown_start_offset"] = (
            proof_span.document_span[0]
            if proof_span.document_span is not None
            else None
        )
        statement["proof_markdown_end_offset"] = (
            proof_span.document_span[1]
            if proof_span.document_span is not None
            else None
        )
        statement["proof_pdf_regions"] = proof_pdf_regions
        statement["proof_line_regions"] = proof_line_regions

        if pdf_regions or line_regions:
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
    extraction_cache: StatementExtractionCache | None = None,
    force_refresh: bool = False,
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
        markdown_text=markdown_text,
        chunk_limit=config.extraction_chunk_limit,
        extraction_payloads=extraction_payloads,
        extraction_cache=extraction_cache,
        force_refresh=force_refresh,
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
    extraction_cache: StatementExtractionCache | None = None,
    force_refresh: bool = False,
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
            extraction_cache=extraction_cache,
            force_refresh=force_refresh,
            progress_callback=progress_callback,
        )
    )
