from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from backend.llm_io.litellm_client import get_client
from backend.research_pipeline.s03_ocr_prep.split_ocr_markdown import (
    DEFAULT_CHUNK_LIMIT,
    split_markdown_file_to_files,
)
from backend.research_pipeline.s04_llm_inference.run_llm_inference import process_single_file
from backend.research_pipeline.s05_postprocess.parse_llm_response_json import process_file
from backend.research_pipeline.s05_postprocess.reference_resolution.equations import load_bbox_index
from backend.research_pipeline.s05_postprocess.resolve_statement_references import resolve_directory
from backend.statement_verifier.normalize import normalize_statement_text
from backend.statement_verifier.scoring import score_statements

from .contracts import EnrichmentConfig, ExtractionConfig, StatementPipelineConfig
from .manifest import record_stage
from .paths import DocumentWorkspace
from .statement_offsets import find_statement_start_offset

logger = logging.getLogger(__name__)

HIGHLIGHT_TOKEN_SET_MIN = 70.0
HIGHLIGHT_PARTIAL_MIN = 84.0
HIGHLIGHT_COMPOSITE_MIN = 72.0


def _run_extraction_chunking(
    workspace: DocumentWorkspace,
    *,
    limit: int = DEFAULT_CHUNK_LIMIT,
) -> dict[str, Any]:
    input_path = workspace.ocr_markdown_path
    if not input_path.exists():
        raise FileNotFoundError(f"OCR markdown output not found: {input_path}")

    written = split_markdown_file_to_files(input_path, workspace.chunks_dir, limit=limit)
    return {
        "limit": limit,
        "chunks_dir": str(workspace.chunks_dir),
        "chunk_count": len(written),
        "chunk_files": [str(path) for path in written],
    }


def _iter_chunk_files(workspace: DocumentWorkspace) -> list[Path]:
    return sorted(path for path in workspace.chunks_dir.glob("*.md") if path.is_file())


def _raw_output_path(workspace: DocumentWorkspace, model: str, chunk_file: Path) -> Path:
    return workspace.llm_raw_dir(model) / f"{chunk_file.stem}.json"


def _normalized_output_path(workspace: DocumentWorkspace, model: str, raw_file: Path) -> Path:
    return workspace.llm_normalized_dir(model) / raw_file.name


async def _run_llm_raw(
    workspace: DocumentWorkspace,
    config: ExtractionConfig,
) -> dict[str, int]:
    prompt_path = Path(config.prompt_file)
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    system_prompt = prompt_path.read_text(encoding="utf-8").strip()
    if not system_prompt:
        raise ValueError(f"Prompt file is empty: {prompt_path}")

    chunk_files = _iter_chunk_files(workspace)
    if not chunk_files:
        raise FileNotFoundError(f"No chunk files found in {workspace.chunks_dir}")

    raw_dir = workspace.llm_raw_dir(config.model)
    raw_dir.mkdir(parents=True, exist_ok=True)

    files_to_process: list[tuple[int, Path, Path]] = []
    skipped = 0
    for idx, chunk_file in enumerate(chunk_files, start=1):
        output_path = _raw_output_path(workspace, config.model, chunk_file)
        if config.skip_existing and output_path.exists():
            skipped += 1
            continue
        files_to_process.append((idx, chunk_file, output_path))

    if not files_to_process:
        return {"processed": 0, "skipped": skipped, "errors": 0}

    client = get_client()
    semaphore = asyncio.Semaphore(max(1, config.concurrency))
    tasks: list[asyncio.Task[tuple[bool, str | None]]] = []

    for i, (idx, chunk_file, output_path) in enumerate(files_to_process):
        tasks.append(
            asyncio.create_task(
                process_single_file(
                    client=client,
                    split_file=chunk_file,
                    output_path=output_path,
                    system_prompt=system_prompt,
                    model=config.model,
                    idx=idx,
                    total=len(chunk_files),
                    semaphore=semaphore,
                    delay_after_request=config.delay_after_request,
                )
            )
        )
        if i < len(files_to_process) - 1 and config.delay_seconds > 0:
            await asyncio.sleep(config.delay_seconds)

    results = await asyncio.gather(*tasks, return_exceptions=True)
    await client.close()

    processed = 0
    errors = 0
    for result in results:
        if isinstance(result, Exception):
            errors += 1
            logger.error("Chunk extraction failed: %s", result)
            continue
        success, error_message = result
        if success:
            processed += 1
        else:
            errors += 1
            if error_message:
                logger.error("Chunk extraction failed: %s", error_message)
    return {"processed": processed, "skipped": skipped, "errors": errors}


def _normalize_raw_outputs(workspace: DocumentWorkspace, model: str) -> dict[str, int]:
    raw_dir = workspace.llm_raw_dir(model)
    normalized_dir = workspace.llm_normalized_dir(model)
    normalized_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    for raw_file in sorted(raw_dir.glob("*.json")):
        process_file(raw_file, _normalized_output_path(workspace, model, raw_file))
        processed += 1
    return {"normalized": processed}


async def _run_extraction_async(workspace: DocumentWorkspace, config: ExtractionConfig) -> dict[str, Any]:
    provider = config.provider.strip().lower()
    if provider in {"llm", "litellm", "openrouter"}:
        raw_summary = await _run_llm_raw(workspace, config)
    elif provider == "fixture":
        raw_summary = {"processed": 0, "skipped": 0, "errors": 0}
    else:
        raise ValueError(f"Unsupported extraction provider: {config.provider}")

    normalized_summary = _normalize_raw_outputs(workspace, config.model)
    return {
        "provider": config.provider,
        "model": config.model,
        "prompt_file": str(config.prompt_file),
        "raw_dir": str(workspace.llm_raw_dir(config.model)),
        "normalized_dir": str(workspace.llm_normalized_dir(config.model)),
        **raw_summary,
        **normalized_summary,
    }


def _run_extraction(workspace: DocumentWorkspace, config: ExtractionConfig) -> dict[str, Any]:
    return asyncio.run(_run_extraction_async(workspace, config))


def _part_source_map(normalized_dir: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for path in sorted(normalized_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        source_file = payload.get("source_file")
        if isinstance(source_file, str) and source_file:
            mapping[path.name] = Path(source_file)
    return mapping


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
    part_sources: dict[str, Path],
    bbox_index: dict[str, Any] | None,
    config: EnrichmentConfig,
) -> list[dict[str, Any]]:
    highlights: list[dict[str, Any]] = []
    chunk_cache: dict[Path, str] = {}
    document_cursor = 0

    for statement in result.get("statements", []):
        part_file = statement.get("part_file")
        chunk_path = part_sources.get(part_file) if isinstance(part_file, str) else None
        chunk_text = ""
        if chunk_path is not None:
            chunk_text = chunk_cache.setdefault(chunk_path, chunk_path.read_text(encoding="utf-8"))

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

        source_chunk = str(chunk_path) if chunk_path else None
        source_offsets = {"start": start, "end": end}
        document_offsets = {"start": document_start, "end": document_end}
        statement["source_chunk"] = source_chunk
        statement["source_offsets"] = source_offsets
        statement["document_offsets"] = document_offsets
        statement["highlight_regions"] = highlight_regions

        highlights.append(
            {
                "statement_index": statement.get("index"),
                "part_file": part_file,
                "source_chunk": source_chunk,
                "source_offsets": source_offsets,
                "document_offsets": document_offsets,
                "highlight_regions": highlight_regions,
            }
        )

    return highlights


def _run_enrichment(
    workspace: DocumentWorkspace,
    *,
    model: str,
    config: EnrichmentConfig,
) -> dict[str, Any]:
    normalized_dir = workspace.llm_normalized_dir(model)
    if not normalized_dir.exists():
        raise FileNotFoundError(f"Normalized extraction output directory not found: {normalized_dir}")

    part_sources = _part_source_map(normalized_dir)
    source_files = [str(path) for path in part_sources.values()]
    bbox_index = load_bbox_index(source_files) if source_files else None
    document_markdown = workspace.ocr_markdown_path.read_text(encoding="utf-8")

    result = resolve_directory(
        normalized_dir,
        link_equation_bboxes=config.link_equation_bboxes,
        bbox_near_window=config.bbox_near_window,
        bbox_global_fallback=config.bbox_global_fallback,
        bbox_anchor_topk=config.bbox_anchor_topk,
    )
    highlights = _attach_statement_highlights(
        result,
        document_markdown=document_markdown,
        part_sources=part_sources,
        bbox_index=bbox_index,
        config=config,
    )

    output_dir = workspace.enriched_dir(model)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = workspace.enriched_resolved_path(model)
    highlights_path = workspace.enriched_highlights_path(model)
    resolved_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    highlights_path.write_text(json.dumps(highlights, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "model": model,
        "resolved_path": str(resolved_path),
        "highlights_path": str(highlights_path),
        "statements_total": len(result.get("statements", [])),
        "highlighted_statements": sum(1 for item in highlights if item["highlight_regions"]),
    }


async def run_statement_pipeline_async(
    workspace: DocumentWorkspace,
    config: StatementPipelineConfig,
) -> dict[str, Any]:
    workspace.ensure_dirs()
    record_stage(
        workspace,
        "statement_pipeline",
        status="running",
        details={
            "extraction_model": config.extraction.model,
            "extraction_provider": config.extraction.provider,
            "extraction_chunk_limit": config.extraction_chunk_limit,
        },
    )

    try:
        chunking = _run_extraction_chunking(workspace, limit=config.extraction_chunk_limit)
        extraction = await _run_extraction_async(workspace, config.extraction)
        enrichment = _run_enrichment(workspace, model=config.extraction.model, config=config.enrichment)
    except Exception as exc:
        record_stage(
            workspace,
            "statement_pipeline",
            status="failed",
            details={
                "extraction_model": config.extraction.model,
                "extraction_provider": config.extraction.provider,
                "extraction_chunk_limit": config.extraction_chunk_limit,
                "error": str(exc),
            },
        )
        raise

    details = {
        "chunking": chunking,
        "extraction": extraction,
        "enrichment": enrichment,
    }
    record_stage(workspace, "statement_pipeline", status="completed", details=details)
    return details


def run_statement_pipeline(
    workspace: DocumentWorkspace,
    config: StatementPipelineConfig,
) -> dict[str, Any]:
    return asyncio.run(run_statement_pipeline_async(workspace, config))
