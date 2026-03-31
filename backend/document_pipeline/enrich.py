from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from backend.research_pipeline.s05_postprocess.reference_resolution.equations import load_bbox_index
from backend.research_pipeline.s05_postprocess.resolve_statement_references import resolve_directory
from backend.research_pipeline.s05_postprocess.repair_llm_outputs import find_statement_start_offset
from backend.statement_verifier.normalize import normalize_statement_text
from backend.statement_verifier.scoring import score_statements

from .contracts import EnrichmentConfig
from .manifest import record_stage
from .paths import DocumentWorkspace

HIGHLIGHT_TOKEN_SET_MIN = 70.0
HIGHLIGHT_PARTIAL_MIN = 84.0
HIGHLIGHT_COMPOSITE_MIN = 72.0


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


def attach_statement_highlights(
    result: dict[str, Any],
    *,
    part_sources: dict[str, Path],
    bbox_index: dict[str, Any] | None,
    config: EnrichmentConfig,
) -> list[dict[str, Any]]:
    highlights: list[dict[str, Any]] = []
    chunk_cache: dict[Path, str] = {}

    for statement in result.get("statements", []):
        part_file = statement.get("part_file")
        chunk_path = part_sources.get(part_file) if isinstance(part_file, str) else None
        chunk_text = ""
        if chunk_path is not None:
            chunk_text = chunk_cache.setdefault(chunk_path, chunk_path.read_text(encoding="utf-8"))

        statement_text = statement.get("statement", "") if isinstance(statement.get("statement"), str) else ""
        start = find_statement_start_offset(chunk_text, statement_text) if chunk_text and statement_text else None
        end = (start + len(statement_text)) if isinstance(start, int) else None
        highlight_regions = _match_highlight_regions(
            statement_text,
            bbox_index,
            max_block_span=config.highlight_max_block_span,
            topk=config.highlight_window_topk,
        )

        source_chunk = str(chunk_path) if chunk_path else None
        source_offsets = {"start": start, "end": end}
        statement["source_chunk"] = source_chunk
        statement["source_offsets"] = source_offsets
        statement["highlight_regions"] = highlight_regions

        highlights.append(
            {
                "statement_index": statement.get("index"),
                "part_file": part_file,
                "source_chunk": source_chunk,
                "source_offsets": source_offsets,
                "highlight_regions": highlight_regions,
            }
        )

    return highlights


def run_enrichment(workspace: DocumentWorkspace, *, model: str, config: EnrichmentConfig) -> dict[str, Any]:
    normalized_dir = workspace.llm_normalized_dir(model)
    if not normalized_dir.exists():
        raise FileNotFoundError(f"Normalized extraction output directory not found: {normalized_dir}")

    record_stage(workspace, "enrichment", status="running", details={"model": model})
    part_sources = _part_source_map(normalized_dir)
    source_files = [str(path) for path in part_sources.values()]
    bbox_index = load_bbox_index(source_files) if source_files else None

    result = resolve_directory(
        normalized_dir,
        link_equation_bboxes=config.link_equation_bboxes,
        bbox_near_window=config.bbox_near_window,
        bbox_global_fallback=config.bbox_global_fallback,
        bbox_anchor_topk=config.bbox_anchor_topk,
    )
    highlights = attach_statement_highlights(
        result,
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

    details = {
        "status": "completed",
        "model": model,
        "resolved_path": str(resolved_path),
        "highlights_path": str(highlights_path),
        "statements_total": len(result.get("statements", [])),
        "highlighted_statements": sum(1 for item in highlights if item["highlight_regions"]),
    }
    record_stage(workspace, "enrichment", status="completed", details=details)
    return details


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Resolve references and attach highlight metadata.")
    parser.add_argument("workspace", type=Path, help="Path to an existing document workspace")
    parser.add_argument("--model", required=True)
    parser.add_argument("--bbox-near-window", type=int, default=40)
    parser.add_argument("--no-bbox-global-fallback", action="store_true")
    parser.add_argument("--bbox-anchor-topk", type=int, default=3)
    parser.add_argument("--highlight-topk", type=int, default=1)
    parser.add_argument("--highlight-max-block-span", type=int, default=6)
    parser.add_argument("--no-link-equation-bboxes", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    workspace = DocumentWorkspace(root=args.workspace.resolve(), document_id=args.workspace.name)
    config = EnrichmentConfig(
        link_equation_bboxes=not args.no_link_equation_bboxes,
        bbox_near_window=args.bbox_near_window,
        bbox_global_fallback=not args.no_bbox_global_fallback,
        bbox_anchor_topk=args.bbox_anchor_topk,
        highlight_window_topk=args.highlight_topk,
        highlight_max_block_span=args.highlight_max_block_span,
    )
    run_enrichment(workspace, model=args.model, config=config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
