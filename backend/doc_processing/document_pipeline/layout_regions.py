from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from doc_processing.statement_verifier.normalize import normalize_statement_text
from doc_processing.statement_verifier.scoring import score_statements

HIGHLIGHT_TOKEN_SET_MIN = 70.0
HIGHLIGHT_PARTIAL_MIN = 84.0
HIGHLIGHT_COMPOSITE_MIN = 72.0


def _region_sort_key(region: dict[str, Any]) -> tuple[int, int, int]:
    return (
        region.get("page_index", -1),
        region.get("global_block_index", -1),
        region.get("block_index", -1),
    )


def block_to_region(block: dict[str, Any]) -> dict[str, Any]:
    return {
        "page_index": block["page_index"],
        "block_index": block["block_index"],
        "global_block_index": block["global_block_index"],
        "bbox_2d": block.get("bbox_2d"),
        "polygon": block.get("polygon"),
        "text_excerpt": block.get("content", "")[:220],
    }


def merge_regions(region_groups: Iterable[Iterable[dict[str, Any]]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    merged: list[dict[str, Any]] = []

    for region_group in region_groups:
        for region in region_group:
            if not isinstance(region, dict):
                continue
            key = (
                region.get("page_index"),
                region.get("block_index"),
                region.get("global_block_index"),
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(region)

    merged.sort(key=_region_sort_key)
    return merged


def match_text_to_regions(
    text: str,
    bbox_index: dict[str, Any] | None,
    *,
    max_block_span: int,
    topk: int,
) -> list[dict[str, Any]]:
    if not bbox_index:
        return []

    query_norm = normalize_statement_text(text)
    if not query_norm:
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

                scores = score_statements(query_norm, candidate_norm)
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
                        "regions": [block_to_region(blocks[idx]) for idx in span],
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
