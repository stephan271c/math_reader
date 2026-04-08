from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from doc_processing.llm_io.litellm_client import get_client, send_llm_request
from doc_processing.research_pipeline.s03_ocr_prep.split_ocr_markdown import (
    DEFAULT_CHUNK_LIMIT,
    parse_markdown_text,
    split_sections_to_chunks,
)
from doc_processing.research_pipeline.s04_llm_inference.run_llm_inference import (
    _normalize_extraction_completion,
)
from doc_processing.research_pipeline.s05_postprocess.reference_resolution.equations import (
    build_bbox_index,
)
from doc_processing.research_pipeline.s05_postprocess.reference_resolution.resolver import (
    build_equation_statement_registry,
    build_statement_registry,
    resolve_references,
)
from doc_processing.statement_verifier.normalize import normalize_statement_text
from doc_processing.statement_verifier.scoring import score_statements

from .contracts import EnrichmentConfig, ExtractionConfig, StatementPipelineConfig
from .statement_offsets import find_statement_start_offset

logger = logging.getLogger(__name__)

HIGHLIGHT_TOKEN_SET_MIN = 70.0
HIGHLIGHT_PARTIAL_MIN = 84.0
HIGHLIGHT_COMPOSITE_MIN = 72.0


@dataclass(slots=True, frozen=True)
class MarkdownChunk:
    chunk_id: str
    text: str


@dataclass(slots=True, frozen=True)
class ExtractionPart:
    part_name: str
    source_chunk_id: str
    source_text: str
    payload: dict[str, Any]


def _build_markdown_chunks(markdown_text: str, *, limit: int = DEFAULT_CHUNK_LIMIT) -> list[MarkdownChunk]:
    if not markdown_text.strip():
        raise ValueError("OCR markdown output is empty.")

    sections = parse_markdown_text(markdown_text)
    raw_chunks = split_sections_to_chunks(sections, limit=limit)
    return [
        MarkdownChunk(chunk_id=f"chunk_{idx:03d}", text=chunk)
        for idx, chunk in enumerate(raw_chunks, start=1)
    ]


async def _extract_markdown_chunk(
    *,
    client: Any,
    chunk: MarkdownChunk,
    system_prompt: str,
    model: str,
    idx: int,
    total: int,
    semaphore: asyncio.Semaphore,
    delay_after_request: float,
) -> dict[str, Any]:
    async with semaphore:
        logger.info("[%d/%d] Extracting statements from %s", idx, total, chunk.chunk_id)
        completion = await send_llm_request(client, chunk.text, system_prompt, model)
        payload = _normalize_extraction_completion(Path(f"{chunk.chunk_id}.md"), completion)
        payload["source_file"] = f"{chunk.chunk_id}.md"
        if delay_after_request > 0:
            await asyncio.sleep(delay_after_request)
        return payload


async def _run_llm_extraction(
    chunks: list[MarkdownChunk],
    config: ExtractionConfig,
) -> list[ExtractionPart]:
    prompt_path = Path(config.prompt_file)
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    system_prompt = prompt_path.read_text(encoding="utf-8").strip()
    if not system_prompt:
        raise ValueError(f"Prompt file is empty: {prompt_path}")

    client = get_client()
    semaphore = asyncio.Semaphore(max(1, config.concurrency))
    try:
        tasks: list[asyncio.Task[dict[str, Any]]] = []
        for idx, chunk in enumerate(chunks, start=1):
            tasks.append(
                asyncio.create_task(
                    _extract_markdown_chunk(
                        client=client,
                        chunk=chunk,
                        system_prompt=system_prompt,
                        model=config.model,
                        idx=idx,
                        total=len(chunks),
                        semaphore=semaphore,
                        delay_after_request=config.delay_after_request,
                    )
                )
            )
            if idx < len(chunks) and config.delay_seconds > 0:
                await asyncio.sleep(config.delay_seconds)
        payloads = await asyncio.gather(*tasks)
    finally:
        await client.close()

    return [
        ExtractionPart(
            part_name=f"{chunk.chunk_id}.json",
            source_chunk_id=chunk.chunk_id,
            source_text=chunk.text,
            payload=payload,
        )
        for chunk, payload in zip(chunks, payloads, strict=True)
    ]


async def _run_extraction_async(
    chunks: list[MarkdownChunk],
    config: ExtractionConfig,
    *,
    extraction_payloads: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[ExtractionPart]]:
    if extraction_payloads is not None:
        if len(extraction_payloads) != len(chunks):
            raise ValueError("Fixture extraction payload count must match markdown chunk count.")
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
                    source_text=chunk.text,
                    payload=payload,
                )
                for chunk, payload in zip(chunks, extraction_payloads, strict=True)
            ],
        )

    provider = config.provider.strip().lower()
    if provider not in {"llm", "litellm", "openrouter"}:
        raise ValueError(f"Unsupported extraction provider: {config.provider}")

    parts = await _run_llm_extraction(chunks, config)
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


def _flatten_extraction_parts(parts: list[ExtractionPart]) -> tuple[list[dict[str, Any]], dict[str, str], int]:
    statements: list[dict[str, Any]] = []
    part_sources: dict[str, str] = {}
    skipped = 0

    for part in parts:
        response = part.payload.get("response")
        if not isinstance(response, list):
            logger.warning("Skipping extraction part with invalid response payload: %s", part.part_name)
            skipped += 1
            continue

        part_sources[part.part_name] = part.source_text
        for local_idx, item in enumerate(response):
            if not isinstance(item, dict):
                logger.warning(
                    "Skipping non-object statement in %s at response[%d]",
                    part.part_name,
                    local_idx,
                )
                continue
            entry = dict(item)
            entry["index"] = len(statements)
            entry["part_file"] = part.part_name
            entry["part_statement_index"] = local_idx
            statements.append(entry)

    return statements, part_sources, skipped


def _match_highlight_regions(
    statement_text: str,
    bbox_index: dict[str, Any] | None,
    *,
    max_block_span: int,
    topk: int,
) -> list[dict[str, Any]]:
    if not bbox_index:
        return []

    statement_norm = normalize_statement_text(statement_text)
    if not statement_norm:
        return []

    blocks: list[dict[str, Any]] = bbox_index["blocks"]
    page_to_blocks: dict[int, list[int]] = bbox_index["page_to_blocks"]
    candidates: list[dict[str, Any]] = []

    for page_index, block_indices in page_to_blocks.items():
        size = len(block_indices)
        for start in range(size):
            for span_len in range(1, max_block_span + 1):
                end = start + span_len
                if end > size:
                    break
                span = block_indices[start:end]
                span_text = "\n".join(blocks[idx]["content"] for idx in span)
                candidate_norm = normalize_statement_text(span_text)
                if not candidate_norm:
                    continue
                scores = score_statements(statement_norm, candidate_norm)
                if not (
                    scores.token_set_ratio >= HIGHLIGHT_TOKEN_SET_MIN
                    or scores.partial_ratio >= HIGHLIGHT_PARTIAL_MIN
                    or scores.composite >= HIGHLIGHT_COMPOSITE_MIN
                ):
                    continue
                candidates.append(
                    {
                        "page_index": page_index,
                        "match_score": scores.as_dict(precision=4),
                        "regions": [
                            {
                                "page_index": blocks[idx]["page_index"],
                                "block_index": blocks[idx]["block_index"],
                                "global_block_index": blocks[idx]["global_block_index"],
                                "bbox_2d": blocks[idx].get("bbox_2d"),
                                "polygon": blocks[idx].get("polygon"),
                                "text_excerpt": blocks[idx].get("content", "")[:220],
                            }
                            for idx in span
                        ],
                    }
                )

    candidates.sort(
        key=lambda item: (
            -item["match_score"]["composite"],
            -item["match_score"]["token_set_ratio"],
            -item["match_score"]["partial_ratio"],
            item["regions"][0]["global_block_index"],
        )
    )
    selected = candidates[: max(1, topk)]
    if not selected:
        return []
    return selected[0]["regions"]


def _attach_statement_highlights(
    result: dict[str, Any],
    *,
    document_markdown: str,
    part_sources: dict[str, str],
    bbox_index: dict[str, Any] | None,
    config: EnrichmentConfig,
) -> list[dict[str, Any]]:
    highlights: list[dict[str, Any]] = []
    document_cursor = 0

    for statement in result.get("statements", []):
        part_file = statement.get("part_file")
        chunk_text = part_sources.get(part_file, "") if isinstance(part_file, str) else ""
        statement_text = statement.get("statement", "") if isinstance(statement.get("statement"), str) else ""

        start = find_statement_start_offset(chunk_text, statement_text) if chunk_text and statement_text else None
        end = (start + len(statement_text)) if isinstance(start, int) else None
        document_start = None
        if document_markdown and statement_text:
            document_start = find_statement_start_offset(
                document_markdown,
                statement_text,
                start_at=document_cursor,
            )
            if document_start is None:
                document_start = find_statement_start_offset(document_markdown, statement_text)
        document_end = (document_start + len(statement_text)) if isinstance(document_start, int) else None
        if isinstance(document_end, int):
            document_cursor = max(document_cursor, document_end)

        highlight_regions = _match_highlight_regions(
            statement_text,
            bbox_index,
            max_block_span=config.highlight_max_block_span,
            topk=config.highlight_window_topk,
        )

        source_offsets = {"start": start, "end": end}
        document_offsets = {"start": document_start, "end": document_end}
        statement["source_chunk"] = part_file.removesuffix(".json") if isinstance(part_file, str) else None
        statement["source_offsets"] = source_offsets
        statement["document_offsets"] = document_offsets
        statement["highlight_regions"] = highlight_regions

        highlights.append(
            {
                "statement_index": statement.get("index"),
                "part_file": part_file,
                "source_chunk": statement.get("source_chunk"),
                "source_offsets": source_offsets,
                "document_offsets": document_offsets,
                "highlight_regions": highlight_regions,
            }
        )

    return highlights


def _build_resolution_summary(
    *,
    document_id: str,
    parts_processed: int,
    parts_skipped: int,
    statements: list[dict[str, Any]],
    stats: dict[str, Any],
    bbox_index: dict[str, Any] | None,
) -> dict[str, Any]:
    absolute_total = stats["absolute_references_total"]
    references_total = stats["references_total"]
    resolution_rate = (
        round(stats["absolute_references_resolved"] / absolute_total, 6) if absolute_total else 0.0
    )
    analysis_success_rate = (
        round(stats["analysis_success_total"] / references_total, 6) if references_total else 0.0
    )
    analysis_citation_rate = (
        round(stats["analysis_citation_total"] / references_total, 6) if references_total else 0.0
    )
    analysis_failure_rate = (
        round(stats["analysis_failure_total"] / references_total, 6) if references_total else 0.0
    )
    analysis_by_kind_summary: dict[str, dict[str, float | int]] = {}
    raw_analysis_by_kind = stats.get("analysis_by_kind", {})
    for kind in ("absolute", "semantic", "relative"):
        kind_counts = raw_analysis_by_kind.get(kind, {"success": 0, "citation": 0, "failure": 0})
        kind_total = kind_counts["success"] + kind_counts["citation"] + kind_counts["failure"]
        analysis_by_kind_summary[kind] = {
            "total": kind_total,
            "success": kind_counts["success"],
            "citation": kind_counts["citation"],
            "failure": kind_counts["failure"],
            "success_rate": round(kind_counts["success"] / kind_total, 6) if kind_total else 0.0,
            "citation_rate": round(kind_counts["citation"] / kind_total, 6) if kind_total else 0.0,
            "failure_rate": round(kind_counts["failure"] / kind_total, 6) if kind_total else 0.0,
        }

    return {
        "document_id": document_id,
        "parts_processed": parts_processed,
        "parts_skipped": parts_skipped,
        "statements_total": len(statements),
        "references_total": references_total,
        "absolute_references_total": stats["absolute_references_total"],
        "absolute_references_resolved": stats["absolute_references_resolved"],
        "absolute_references_unresolved": stats["absolute_references_unresolved"],
        "resolution_rate": resolution_rate,
        "analysis_success_total": stats["analysis_success_total"],
        "analysis_citation_total": stats["analysis_citation_total"],
        "analysis_failure_total": stats["analysis_failure_total"],
        "analysis_success_rate": analysis_success_rate,
        "analysis_citation_rate": analysis_citation_rate,
        "analysis_failure_rate": analysis_failure_rate,
        "analysis_by_kind": analysis_by_kind_summary,
        "equation_references_total": stats["equation_references_total"],
        "equation_references_linked_statement": stats["equation_references_linked_statement"],
        "equation_references_linked_bbox_only": stats["equation_references_linked_bbox_only"],
        "equation_references_unresolved": stats["equation_references_unresolved"],
        "equation_labels_total": stats["equation_labels_total"],
        "equation_labels_matched_near_bbox": stats["equation_labels_matched_near_bbox"],
        "equation_labels_matched_global_bbox": stats["equation_labels_matched_global_bbox"],
        "equation_labels_matched_statement_fallback": stats["equation_labels_matched_statement_fallback"],
        "equation_labels_unmatched": stats["equation_labels_unmatched"],
        "programmatic_reference_total": stats["programmatic_reference_total"],
        "structured_comparable_reference_total": stats["structured_comparable_reference_total"],
        "exact_match_total": stats["exact_match_total"],
        "same_type_wrong_locator_total": stats["same_type_wrong_locator_total"],
        "same_locator_wrong_type_total": stats["same_locator_wrong_type_total"],
        "ambiguous_total": stats["ambiguous_total"],
        "structured_only_total": stats["structured_only_total"],
        "programmatic_only_total": stats["programmatic_only_total"],
        "resolution_method_counts": dict(sorted(stats["resolution_method_counts"].items())),
        "unresolved_resolution_method_counts": dict(sorted(stats["unresolved_resolution_method_counts"].items())),
        "bbox_index_loaded": bool(bbox_index),
    }


def _run_enrichment(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any],
    parts: list[ExtractionPart],
    config: EnrichmentConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    statements, part_sources, parts_skipped = _flatten_extraction_parts(parts)
    registry = build_statement_registry(statements)
    equation_statement_registry = build_equation_statement_registry(statements)
    bbox_index = build_bbox_index(document_id, ocr_blocks) if ocr_blocks else None

    stats, _unresolved = resolve_references(
        statements,
        registry,
        equation_statement_registry,
        bbox_index=bbox_index,
        link_equation_bboxes=config.link_equation_bboxes,
        bbox_near_window=config.bbox_near_window,
        bbox_global_fallback=config.bbox_global_fallback,
        bbox_anchor_topk=config.bbox_anchor_topk,
    )
    highlights = _attach_statement_highlights(
        {"statements": statements},
        document_markdown=markdown_text,
        part_sources=part_sources,
        bbox_index=bbox_index,
        config=config,
    )
    result = {
        "statements": statements,
        "summary": _build_resolution_summary(
            document_id=document_id,
            parts_processed=len(parts) - parts_skipped,
            parts_skipped=parts_skipped,
            statements=statements,
            stats=stats,
            bbox_index=bbox_index,
        ),
    }
    details = {
        "statements_total": len(result.get("statements", [])),
        "highlighted_statements": sum(1 for item in highlights if item["highlight_regions"]),
    }
    return result, highlights, details


async def run_statement_pipeline_async(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any],
    config: StatementPipelineConfig,
    extraction_payloads: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    chunks = _build_markdown_chunks(markdown_text, limit=config.extraction_chunk_limit)
    chunking = {
        "limit": config.extraction_chunk_limit,
        "chunk_count": len(chunks),
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "char_count": len(chunk.text),
            }
            for chunk in chunks
        ],
    }

    extraction, parts = await _run_extraction_async(
        chunks,
        config.extraction,
        extraction_payloads=extraction_payloads,
    )
    resolved_statements, highlights, enrichment = _run_enrichment(
        document_id=document_id,
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        parts=parts,
        config=config.enrichment,
    )
    return {
        "chunking": chunking,
        "extraction": extraction,
        "enrichment": enrichment,
        "resolved_statements": resolved_statements,
        "statement_highlights": highlights,
    }


def run_statement_pipeline(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any],
    config: StatementPipelineConfig,
    extraction_payloads: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return asyncio.run(
        run_statement_pipeline_async(
            document_id=document_id,
            markdown_text=markdown_text,
            ocr_blocks=ocr_blocks,
            config=config,
            extraction_payloads=extraction_payloads,
        )
    )
