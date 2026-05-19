from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical as normalize_label,
)
from doc_processing.latex_utils.references.parsing import TAG_RE
from doc_processing.statement_verifier.normalize import normalize_statement_text
from doc_processing.statement_verifier.scoring import score_statements

if TYPE_CHECKING:
    from .resolver import ResolutionContext

logger = logging.getLogger(__name__)

PAREN_BBOX_EQ_RE = re.compile(r"\(\s*([A-Za-z]?\d+(?:\.\d+)+)\s*\)")
MATHY_CONTENT_RE = re.compile(
    r"(?:\\tag\s*\{|\\begin\{|\\frac|\\sum|\\int|\\left|\\right|\$\$|[=+\-*/^_])",
    re.IGNORECASE,
)

ANCHOR_TOKEN_SET_MIN = 88.0
ANCHOR_PARTIAL_MIN = 92.0
ANCHOR_FALLBACK_COMPOSITE_MIN = 70.0
ASSOC_TOKEN_SET_MIN = 72.0
ASSOC_PARTIAL_MIN = 86.0
ASSOC_COMPOSITE_MIN = 75.0


def _resolve_source_path(raw: str) -> Path | None:
    candidate = Path(raw)
    if candidate.exists():
        return candidate
    relative = Path.cwd() / raw
    if relative.exists():
        return relative
    return None


def derive_bbox_file(source_files: list[str]) -> tuple[str | None, Path | None]:
    for raw_source in source_files:
        source_path = _resolve_source_path(raw_source)
        if source_path is None:
            continue
        if source_path.parent.name == "split":
            paper_dir = source_path.parent.parent
            paper_id = paper_dir.name
            bbox_file = paper_dir / f"{paper_id}.json"
            if bbox_file.exists():
                return paper_id, bbox_file
        if source_path.parent.name == "chunks":
            workspace_dir = source_path.parent.parent
            document_id = workspace_dir.name
            bbox_file = workspace_dir / "ocr" / "blocks.json"
            if bbox_file.exists():
                return document_id, bbox_file
    return None, None


def _is_equation_like_bbox_block(raw_block: dict[str, Any], content: str) -> bool:
    label = str(raw_block.get("label") or "").lower()
    native_label = str(raw_block.get("native_label") or "").lower()
    if any(token in label for token in ("formula", "equation", "math")):
        return True
    if any(token in native_label for token in ("formula", "equation", "math")):
        return True
    return bool(MATHY_CONTENT_RE.search(content))


def build_bbox_index(
    document_id: str, payload: dict[str, Any] | list[Any]
) -> dict[str, Any] | None:
    if isinstance(payload, dict):
        raw_pages = payload.get("pages")
    else:
        raw_pages = payload

    if not isinstance(raw_pages, list):
        logger.warning("Unexpected bbox schema for %s", document_id)
        return None

    blocks: list[dict[str, Any]] = []
    tag_to_blocks: dict[str, list[int]] = defaultdict(list)
    paren_eq_to_blocks: dict[str, list[int]] = defaultdict(list)
    page_to_blocks: dict[int, list[int]] = defaultdict(list)
    block_position_in_page: dict[int, int] = {}

    for page_index, page in enumerate(raw_pages):
        if not isinstance(page, list):
            continue
        for page_seq, raw_block in enumerate(page):
            if not isinstance(raw_block, dict):
                continue
            content = raw_block.get("content")
            if not isinstance(content, str) or not content.strip():
                continue

            global_block_index = len(blocks)
            block = {
                "paper_id": document_id,
                "page_index": page_index,
                "page_block_seq": page_seq,
                "block_index": raw_block.get("index", page_seq),
                "global_block_index": global_block_index,
                "label": raw_block.get("label"),
                "native_label": raw_block.get("native_label"),
                "bbox_2d": raw_block.get("bbox_2d"),
                "polygon": raw_block.get("polygon"),
                "content": content,
                "norm": normalize_statement_text(content),
            }
            blocks.append(block)
            page_to_blocks[page_index].append(global_block_index)
            block_position_in_page[global_block_index] = (
                len(page_to_blocks[page_index]) - 1
            )

            for match in TAG_RE.finditer(content):
                tag_label = normalize_label(match.group(1))
                if tag_label:
                    tag_to_blocks[tag_label].append(global_block_index)

            if _is_equation_like_bbox_block(raw_block, content):
                for match in PAREN_BBOX_EQ_RE.finditer(content):
                    paren_label = normalize_label(match.group(1))
                    if paren_label:
                        paren_eq_to_blocks[paren_label].append(global_block_index)

    return {
        "paper_id": document_id,
        "bbox_file": None,
        "blocks": blocks,
        "tag_to_blocks": tag_to_blocks,
        "paren_eq_to_blocks": paren_eq_to_blocks,
        "page_to_blocks": page_to_blocks,
        "block_position_in_page": block_position_in_page,
    }


def load_bbox_index(source_files: list[str]) -> dict[str, Any] | None:
    paper_id, bbox_file = derive_bbox_file(source_files)
    if not paper_id or not bbox_file:
        return None

    try:
        payload = json.loads(bbox_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("Could not parse bbox file: %s", bbox_file)
        return None

    index = build_bbox_index(paper_id, payload)
    if index is None:
        logger.warning("Unexpected bbox schema in %s", bbox_file)
        return None
    index["bbox_file"] = str(bbox_file)
    return index


def _bbox_snapshot(
    block: dict[str, Any],
    *,
    matched_equation_label: str,
    distance_to_anchor: int | None,
    match_score: dict[str, float] | None = None,
) -> dict[str, Any]:
    return {
        "paper_id": block["paper_id"],
        "page_index": block["page_index"],
        "block_index": block["block_index"],
        "global_block_index": block["global_block_index"],
        "label": block.get("label"),
        "native_label": block.get("native_label"),
        "bbox_2d": block.get("bbox_2d"),
        "polygon": block.get("polygon"),
        "text_excerpt": block.get("content", "")[:220],
        "matched_equation_label": matched_equation_label,
        "distance_to_anchor": distance_to_anchor,
        "match_score": match_score,
    }


def _build_anchor_candidates(
    statement_text: str,
    bbox_index: dict[str, Any],
    topk: int,
) -> list[dict[str, Any]]:
    statement_norm = normalize_statement_text(statement_text)
    if not statement_norm:
        return []

    blocks: list[dict[str, Any]] = bbox_index["blocks"]
    page_to_blocks: dict[int, list[int]] = bbox_index["page_to_blocks"]

    accepted: list[dict[str, Any]] = []
    best_fallback: dict[str, Any] | None = None

    for page_index, page_block_indices in page_to_blocks.items():
        size = len(page_block_indices)
        for start in range(size):
            for length in (1, 2, 3):
                if start + length > size:
                    break
                span_indices = page_block_indices[start : start + length]
                span_blocks = [blocks[idx] for idx in span_indices]
                window_text = "\n".join(block["content"] for block in span_blocks)
                window_norm = normalize_statement_text(window_text)
                if not window_norm:
                    continue

                scores = score_statements(statement_norm, window_norm)
                score_dict = scores.as_dict(precision=4)
                candidate = {
                    "page_index": page_index,
                    "start_global_block_index": span_indices[0],
                    "end_global_block_index": span_indices[-1],
                    "anchor_global_block_index": span_indices[0],
                    "match_score": score_dict,
                    "bbox_refs": [
                        _bbox_snapshot(
                            block,
                            matched_equation_label="anchor",
                            distance_to_anchor=0,
                            match_score=score_dict,
                        )
                        for block in span_blocks
                    ],
                }

                passes = (
                    scores.token_set_ratio >= ANCHOR_TOKEN_SET_MIN
                    or scores.partial_ratio >= ANCHOR_PARTIAL_MIN
                )
                if passes:
                    accepted.append(candidate)

                if best_fallback is None:
                    best_fallback = candidate
                else:
                    current = best_fallback["match_score"]
                    if candidate["match_score"]["composite"] > current["composite"] or (
                        candidate["match_score"]["composite"] == current["composite"]
                        and candidate["match_score"]["token_set_ratio"]
                        > current["token_set_ratio"]
                    ):
                        best_fallback = candidate

    candidates = accepted
    if (
        not candidates
        and best_fallback
        and best_fallback["match_score"]["composite"] >= ANCHOR_FALLBACK_COMPOSITE_MIN
    ):
        candidates = [best_fallback]

    candidates.sort(
        key=lambda item: (
            -item["match_score"]["composite"],
            -item["match_score"]["token_set_ratio"],
            -item["match_score"]["partial_ratio"],
            item["start_global_block_index"],
        )
    )
    return candidates[: max(1, topk)]


def _match_equation_label_to_bboxes(
    label: str,
    bbox_index: dict[str, Any],
    anchor_global_index: int | None,
    near_window: int,
    global_fallback: bool,
    excluded_positions: set[int] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    blocks = bbox_index["blocks"]
    excluded = excluded_positions or set()

    def _select_positions(
        positions: list[int],
        *,
        near_source: str,
        global_source: str,
    ) -> tuple[str, list[int]]:
        usable_positions = [pos for pos in positions if pos not in excluded]
        if not usable_positions and positions:
            return "unmatched", []

        selected_positions: list[int] = []
        source = "unmatched"

        if anchor_global_index is not None:
            near_positions = [
                pos
                for pos in usable_positions
                if abs(pos - anchor_global_index) <= near_window
            ]
            if near_positions:
                selected_positions = near_positions
                source = near_source

        if not selected_positions and global_fallback:
            selected_positions = usable_positions
            source = global_source

        return source, selected_positions

    tag_positions = list(bbox_index["tag_to_blocks"].get(label, []))
    source, selected_positions = _select_positions(
        tag_positions,
        near_source="near_bbox_tag",
        global_source="global_bbox_tag",
    )

    if not selected_positions:
        paren_positions = list(bbox_index.get("paren_eq_to_blocks", {}).get(label, []))
        source, selected_positions = _select_positions(
            paren_positions,
            near_source="near_bbox_paren",
            global_source="global_bbox_paren",
        )

    if not selected_positions:
        return "unmatched", []

    selected_positions.sort(
        key=lambda pos: (
            abs(pos - anchor_global_index)
            if anchor_global_index is not None
            else 10**9,
            blocks[pos]["page_index"],
            blocks[pos]["global_block_index"],
        )
    )

    snapshots: list[dict[str, Any]] = []
    for pos in selected_positions:
        block = blocks[pos]
        distance = (
            abs(pos - anchor_global_index) if anchor_global_index is not None else None
        )
        snapshots.append(
            _bbox_snapshot(
                block,
                matched_equation_label=label,
                distance_to_anchor=distance,
            )
        )

    return source, snapshots


def _associate_bbox_to_statement(
    bbox_ref: dict[str, Any],
    *,
    referring_statement_index: int,
    statements: list[dict[str, Any]],
    statement_norms: dict[int, str],
    bbox_index: dict[str, Any],
) -> tuple[int | None, dict[str, float] | None]:
    blocks = bbox_index["blocks"]
    page_to_blocks = bbox_index["page_to_blocks"]
    block_position_in_page = bbox_index["block_position_in_page"]

    global_idx = bbox_ref["global_block_index"]
    block = blocks[global_idx]
    page_index = block["page_index"]
    page_block_indices = page_to_blocks.get(page_index, [])
    if not page_block_indices:
        return None, None

    center_pos = block_position_in_page.get(global_idx)
    if center_pos is None:
        return None, None

    left = max(0, center_pos - 2)
    right = min(len(page_block_indices), center_pos + 3)
    context_indices = page_block_indices[left:right]
    context_text = "\n".join(blocks[idx]["content"] for idx in context_indices)
    context_norm = normalize_statement_text(context_text)
    if not context_norm:
        return None, None

    accepted: list[tuple[int, dict[str, float]]] = []
    for statement in statements:
        statement_index = statement["index"]
        target_norm = statement_norms.get(statement_index, "")
        if not target_norm:
            continue
        scores = score_statements(context_norm, target_norm)
        if (
            scores.token_set_ratio >= ASSOC_TOKEN_SET_MIN
            and scores.partial_ratio >= ASSOC_PARTIAL_MIN
            and scores.composite >= ASSOC_COMPOSITE_MIN
        ):
            accepted.append((statement_index, scores.as_dict(precision=4)))

    if not accepted:
        return None, None

    accepted.sort(
        key=lambda item: (
            -item[1]["composite"],
            abs(item[0] - referring_statement_index),
            item[0],
        )
    )
    return accepted[0][0], accepted[0][1]


def _dedupe_bbox_refs(refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for ref in refs:
        key = (
            ref.get("paper_id"),
            ref.get("page_index"),
            ref.get("block_index"),
            ref.get("global_block_index"),
            ref.get("matched_equation_label"),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(ref)
    return deduped


def _link_equation_reference(
    ref_copy: dict[str, Any],
    *,
    statement: dict[str, Any],
    context: ResolutionContext,
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
    allow_statement_links: bool,
) -> list[int]:
    context.stats["equation_references_total"] += 1

    raw_labels = ref_copy.get("equation_labels")
    normalized_labels: list[str] = []
    seen_labels: set[str] = set()
    if isinstance(raw_labels, list):
        for label in raw_labels:
            normalized = normalize_label(label)
            if normalized and normalized not in seen_labels:
                seen_labels.add(normalized)
                normalized_labels.append(normalized)

    search_mode = "near_then_global" if bbox_global_fallback else "near_only"
    equation_link = {
        "status": "unresolved",
        "equation_labels": normalized_labels,
        "search_mode": search_mode,
        "statement_anchor_bboxes": [],
        "equation_bbox_matches": [],
        "linked_statement_indices": [],
        "linked_bbox_refs": [],
    }

    if not normalized_labels:
        context.stats["equation_references_unresolved"] += 1
        ref_copy["equation_link"] = equation_link
        return []

    context.stats["equation_labels_total"] += len(normalized_labels)

    statement_index = statement["index"]
    anchors: list[dict[str, Any]] = []
    if context.bbox_index:
        if statement_index not in context.anchor_cache:
            context.anchor_cache[statement_index] = _build_anchor_candidates(
                statement.get("statement", ""),
                context.bbox_index,
                topk=bbox_anchor_topk,
            )
        anchors = context.anchor_cache.get(statement_index, [])
    equation_link["statement_anchor_bboxes"] = anchors

    primary_anchor_index = anchors[0]["anchor_global_block_index"] if anchors else None
    excluded_positions: set[int] = set()
    if context.bbox_index and anchors:
        max_index = len(context.bbox_index["blocks"]) - 1
        for anchor in anchors:
            start = int(
                anchor.get(
                    "start_global_block_index",
                    anchor.get("anchor_global_block_index", -1),
                )
            )
            end = int(anchor.get("end_global_block_index", start))
            if start < 0:
                continue
            for pos in range(max(0, start), min(max_index, end) + 1):
                block = context.bbox_index["blocks"][pos]
                if not _is_equation_like_bbox_block(block, block.get("content", "")):
                    excluded_positions.add(pos)
            if start - 1 >= 0:
                prev_block = context.bbox_index["blocks"][start - 1]
                if not _is_equation_like_bbox_block(
                    prev_block, prev_block.get("content", "")
                ):
                    excluded_positions.add(start - 1)
            if end + 1 <= max_index:
                next_block = context.bbox_index["blocks"][end + 1]
                if not _is_equation_like_bbox_block(
                    next_block, next_block.get("content", "")
                ):
                    excluded_positions.add(end + 1)

    linked_statement_indices: set[int] = set()
    linked_bbox_refs: list[dict[str, Any]] = []

    for label in normalized_labels:
        label_match = {
            "equation_label": label,
            "source": "unmatched",
            "bbox_refs": [],
            "statement_indices": [],
        }

        bbox_refs: list[dict[str, Any]] = []
        source = "unmatched"
        if context.bbox_index:
            source, bbox_refs = _match_equation_label_to_bboxes(
                label,
                context.bbox_index,
                anchor_global_index=primary_anchor_index,
                near_window=bbox_near_window,
                global_fallback=bbox_global_fallback,
                excluded_positions=excluded_positions,
            )

        label_statement_indices: set[int] = set()
        if bbox_refs:
            if source.startswith("near_bbox"):
                context.stats["equation_labels_matched_near_bbox"] += 1
            elif source.startswith("global_bbox"):
                context.stats["equation_labels_matched_global_bbox"] += 1

            if allow_statement_links:
                association_candidates: list[tuple[int, dict[str, float]]] = []
                for bbox_ref in bbox_refs:
                    match_idx, match_score = _associate_bbox_to_statement(
                        bbox_ref,
                        referring_statement_index=statement_index,
                        statements=context.statements,
                        statement_norms=context.statement_norms,
                        bbox_index=context.bbox_index,
                    )
                    if match_idx is not None and match_score is not None:
                        bbox_ref["match_score"] = match_score
                        association_candidates.append((match_idx, match_score))

                if association_candidates:
                    association_candidates.sort(
                        key=lambda item: (
                            -item[1]["composite"],
                            abs(item[0] - statement_index),
                            item[0],
                        )
                    )
                    label_statement_indices.add(association_candidates[0][0])

        else:
            fallback_indices = list(context.equation_statement_registry.get(label, []))
            if fallback_indices and allow_statement_links:
                source = "statement_equations_fallback"
                context.stats["equation_labels_matched_statement_fallback"] += 1
                label_statement_indices.update(fallback_indices)

        if source == "unmatched":
            context.stats["equation_labels_unmatched"] += 1

        label_match["source"] = source
        label_match["bbox_refs"] = bbox_refs
        label_match["statement_indices"] = sorted(label_statement_indices)
        equation_link["equation_bbox_matches"].append(label_match)

        linked_statement_indices.update(label_statement_indices)
        linked_bbox_refs.extend(bbox_refs)

    sorted_statement_indices = sorted(linked_statement_indices)
    if sorted_statement_indices:
        equation_link["status"] = "linked_statement"
        equation_link["linked_statement_indices"] = sorted_statement_indices
        context.stats["equation_references_linked_statement"] += 1
    elif linked_bbox_refs:
        equation_link["status"] = "linked_bbox_only"
        equation_link["linked_bbox_refs"] = _dedupe_bbox_refs(linked_bbox_refs)
        context.stats["equation_references_linked_bbox_only"] += 1
    else:
        equation_link["status"] = "unresolved"
        context.stats["equation_references_unresolved"] += 1

    ref_copy["equation_link"] = equation_link
    return sorted_statement_indices
