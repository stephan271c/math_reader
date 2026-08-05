"""Link equation references to statements or OCR bbox evidence.

The policy is conservative: nearby bbox matches are preferred, global bbox
fallback is gated by caller configuration, and statement fallback only runs when
the caller allows an equation label to stand in for normal statement resolution.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.layout.artifacts.bbox_index import (
    DocumentBboxIndex,
    IndexedOcrBlock,
    block_positions_for_markdown_span,
    build_document_statement_bbox_index,
    is_formula_classified_bbox_block,
    prepare_statement_bbox_windows,
)
from doc_processing.layout.artifacts.ocr_blocks import parse_external_ocr_blocks_payload
from doc_processing.layout.geometry import bbox_to_rect, scale_ocr_1000_bbox_to_page
from doc_processing.matching.scoring import score_statements
from doc_processing.references.equation_link import (
    EquationGeometryResolution,
    EquationLink,
    EquationSemanticResolution,
    equation_bbox_ref_identity_key,
)
from doc_processing.references.equation_locator import parse_equation_locator

if TYPE_CHECKING:
    from .context import ResolutionContext
    from .contracts import InternalReferenceResolverStatementPayload
    from .stats import ResolutionStats

logger = logging.getLogger(__name__)

ANCHOR_TOKEN_SET_MIN = 88.0
ANCHOR_PARTIAL_MIN = 92.0
ANCHOR_FALLBACK_COMPOSITE_MIN = 70.0
ASSOC_TOKEN_SET_MIN = 72.0
ASSOC_PARTIAL_MIN = 86.0
ASSOC_COMPOSITE_MIN = 75.0


def derive_bbox_file(source_files: list[str]) -> tuple[str | None, Path | None]:
    """Locate the OCR bbox artifact implied by known extraction layouts."""
    for raw_source in source_files:
        source_path = Path(raw_source)
        if not source_path.exists():
            source_path = Path.cwd() / raw_source
        if not source_path.exists():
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


def load_bbox_index(source_files: list[str]) -> DocumentBboxIndex | None:
    """Load bbox evidence if available; malformed or absent OCR data is non-fatal."""
    paper_id, bbox_file = derive_bbox_file(source_files)
    if not paper_id or not bbox_file:
        return None

    try:
        raw_payload: object = json.loads(bbox_file.read_text(encoding="utf-8"))
        payload = parse_external_ocr_blocks_payload(raw_payload)
    except (OSError, json.JSONDecodeError, ValueError):
        logger.warning("Could not parse OCR bbox file: %s", bbox_file)
        return None

    index = build_document_statement_bbox_index(paper_id, payload)
    index["bbox_file"] = str(bbox_file)
    return index


def _bbox_snapshot(
    block: IndexedOcrBlock,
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
        "label": block["label"],
        "native_label": block["native_label"],
        "bbox_2d": block["bbox_2d"],
        "polygon": block["polygon"],
        "text_excerpt": block["content"][:220],
        "matched_equation_label": matched_equation_label,
        "distance_to_anchor": distance_to_anchor,
        "match_score": match_score,
    }


def _build_anchor_candidates(
    statement_text: str,
    bbox_index: DocumentBboxIndex,
    topk: int,
    *,
    statement_norm: str | None = None,
    page_indices: Collection[int] | None = None,
) -> list[dict[str, Any]]:
    if statement_norm is None:
        statement_norm = normalize_statement_text(statement_text)
    if not statement_norm:
        return []

    blocks = bbox_index["blocks"]

    accepted: list[dict[str, Any]] = []
    best_fallback: dict[str, Any] | None = None

    for window in prepare_statement_bbox_windows(bbox_index, max_block_span=3):
        page_index = window.page_index
        if page_indices is not None and page_index not in page_indices:
            continue
        span_indices = window.block_positions
        span_blocks = [blocks[idx] for idx in span_indices]
        window_norm = window.norm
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
        # Anchor fallback keeps equation linking available when OCR text is noisy,
        # but still requires enough statement similarity to bound bbox searches.
        candidates = [best_fallback]

    candidates.sort(
        key=lambda item: (
            -item["match_score"]["composite"],
            -item["match_score"]["token_set_ratio"],
            -item["match_score"]["partial_ratio"],
            -item["match_score"]["token_precision"],
            abs(item["match_score"]["len_ratio"] - 1.0),
            item["start_global_block_index"],
        )
    )
    return candidates[: max(1, topk)]


def _direct_anchor_candidates(
    statement: Mapping[str, Any],
    bbox_index: DocumentBboxIndex,
) -> list[dict[str, Any]]:
    start = statement.get("markdown_start_offset")
    end = statement.get("markdown_end_offset")
    if (
        not isinstance(start, int)
        or isinstance(start, bool)
        or not isinstance(end, int)
        or isinstance(end, bool)
    ):
        return []

    positions = block_positions_for_markdown_span(
        bbox_index,
        start=start,
        end=end,
    )
    if not positions:
        return []
    blocks = bbox_index["blocks"]
    span_blocks = [blocks[position] for position in positions]
    return [
        {
            "page_index": span_blocks[0]["page_index"],
            "start_global_block_index": positions[0],
            "end_global_block_index": positions[-1],
            "anchor_global_block_index": positions[0],
            "anchor_source": "markdown_block_span",
            "match_score": None,
            "bbox_refs": [
                _bbox_snapshot(
                    block,
                    matched_equation_label="anchor",
                    distance_to_anchor=0,
                )
                for block in span_blocks
            ],
        }
    ]


def _statement_anchor_candidates(
    statement: Mapping[str, Any],
    context: ResolutionContext,
    *,
    topk: int,
) -> list[dict[str, Any]]:
    bbox_index = context.bbox_index
    if bbox_index is None:
        return []

    direct = _direct_anchor_candidates(statement, bbox_index)
    if direct:
        return direct

    pages = _statement_pages(statement)
    statement_index = statement.get("index")
    return _build_anchor_candidates(
        str(statement.get("statement") or ""),
        bbox_index,
        topk=topk,
        statement_norm=(
            context.statement_norms.get(statement_index, "")
            if isinstance(statement_index, int)
            and not isinstance(statement_index, bool)
            else ""
        ),
        page_indices=pages or None,
    )


def _match_equation_label_to_bboxes(
    label: str,
    bbox_index: DocumentBboxIndex,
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
            # Global bbox search is deliberately explicit because repeated equation
            # labels across pages can otherwise look like high-confidence matches.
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
        paren_positions = list(bbox_index["paren_eq_to_blocks"].get(label, []))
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
    statements: Sequence[InternalReferenceResolverStatementPayload],
    statement_norms: dict[int, str],
    bbox_index: DocumentBboxIndex,
) -> tuple[int | None, dict[str, float] | None]:
    blocks = bbox_index["blocks"]
    page_to_blocks = bbox_index["page_to_blocks"]
    block_position_in_page = bbox_index["block_position_in_page"]

    global_idx = bbox_ref["global_block_index"]
    block = blocks[global_idx]
    page_index = block["page_index"]
    page_block_indices = page_to_blocks[page_index]

    center_pos = block_position_in_page[global_idx]

    left = max(0, center_pos - 2)
    right = min(len(page_block_indices), center_pos + 3)
    context_indices = tuple(page_block_indices[left:right])
    prepare_statement_bbox_windows(
        bbox_index,
        max_block_span=len(context_indices),
    )
    context_window = bbox_index["statement_window_by_positions"].get(context_indices)
    context_norm = context_window.norm if context_window is not None else ""
    if not context_norm:
        return None, None

    accepted: list[tuple[int, dict[str, float]]] = []
    for statement in statements:
        statement_index = statement["index"]
        if statement_index == referring_statement_index:
            continue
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
        key = equation_bbox_ref_identity_key(ref)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(ref)
    return deduped


_PRECEDING_EQUATION_CUE = re.compile(
    r"\b(?:previous|previously|preceding|above|earlier|prior|former)\b",
    re.IGNORECASE,
)
_FOLLOWING_EQUATION_CUE = re.compile(
    r"\b(?:following|below|next|subsequent|later|latter)\b",
    re.IGNORECASE,
)


def _statement_coordinate(statement: Mapping[str, Any]) -> int | None:
    value = statement.get("markdown_start_offset")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _select_owner_candidate(
    candidates: Sequence[int],
    *,
    source_statement: InternalReferenceResolverStatementPayload,
    context: ResolutionContext,
    raw_reference: object,
) -> tuple[int | None, list[dict[str, Any]], dict[str, Any], bool]:
    unique = sorted(set(candidates))
    if not unique:
        return None, [], {}, False

    source_index = source_statement["index"]
    source_coordinate = _statement_coordinate(source_statement)
    raw = raw_reference if isinstance(raw_reference, str) else ""
    cue = (
        "preceding"
        if _PRECEDING_EQUATION_CUE.search(raw)
        else "following"
        if _FOLLOWING_EQUATION_CUE.search(raw)
        else None
    )

    def _facts(index: int) -> dict[str, Any]:
        statement = context.statement_by_index.get(index, {})
        coordinate = _statement_coordinate(statement)
        return {
            "owner_statement_index": index,
            "direction": (
                "preceding"
                if index < source_index
                else "following"
                if index > source_index
                else "same_statement"
            ),
            "markdown_offset_distance": (
                abs(coordinate - source_coordinate)
                if coordinate is not None and source_coordinate is not None
                else None
            ),
            "statement_index_distance": abs(index - source_index),
        }

    facts = [_facts(index) for index in unique]

    def _rank(item: dict[str, Any]) -> tuple[int, int, int, int, int]:
        index = int(item["owner_statement_index"])
        direction = item["direction"]
        cue_penalty = 0 if cue is None or direction == cue else 1
        preceding_penalty = 0 if index <= source_index else 1
        offset_distance = item["markdown_offset_distance"]
        return (
            cue_penalty,
            preceding_penalty,
            offset_distance if isinstance(offset_distance, int) else 10**12,
            int(item["statement_index_distance"]),
            index,
        )

    facts.sort(key=_rank)
    chosen = int(facts[0]["owner_statement_index"])
    locality = {
        "direction_cue": cue,
        "source_statement_index": source_index,
        "source_markdown_offset": source_coordinate,
        "selected_owner_statement_index": chosen,
    }
    return chosen, facts[1:], locality, len(facts) > 1


def _statement_pages(statement: Mapping[str, Any]) -> set[int]:
    pages: set[int] = set()
    for field_name in (
        "pdf_regions",
        "line_regions",
        "proof_pdf_regions",
        "proof_line_regions",
    ):
        regions = statement.get(field_name)
        if not isinstance(regions, list):
            continue
        for region in regions:
            if not isinstance(region, Mapping):
                continue
            page = region.get("page_index")
            if isinstance(page, int) and not isinstance(page, bool):
                pages.add(page)
    return pages


def _statement_owner_regions(statement: Mapping[str, Any]) -> list[dict[str, Any]]:
    regions: list[dict[str, Any]] = []
    for field_name in (
        "pdf_regions",
        "line_regions",
        "proof_pdf_regions",
        "proof_line_regions",
    ):
        value = statement.get(field_name)
        if not isinstance(value, list):
            continue
        for raw_region in value:
            if isinstance(raw_region, Mapping):
                region = dict(raw_region)
                region["region_role"] = field_name
                regions.append(region)
    return regions


def _compute_trusted_statement_block_positions(
    statement: Mapping[str, Any], context: ResolutionContext
) -> frozenset[int]:
    positions: set[int] = set()
    bbox_index = context.bbox_index
    if bbox_index is None:
        return frozenset()
    blocks = bbox_index["blocks"]
    for field_name in (
        "pdf_regions",
        "line_regions",
        "proof_pdf_regions",
        "proof_line_regions",
    ):
        regions = statement.get(field_name)
        if not isinstance(regions, list):
            continue
        for region in regions:
            if not isinstance(region, Mapping):
                continue
            context.bbox_ownership_counts.regions_scanned += 1
            global_index = region.get("global_block_index")
            if (
                isinstance(global_index, int)
                and not isinstance(global_index, bool)
                and 0 <= global_index < len(blocks)
            ):
                positions.add(global_index)
                continue
            page = region.get("page_index")
            block_index = region.get("block_index")
            if not isinstance(page, int) or isinstance(page, bool):
                continue
            if not isinstance(block_index, int) or isinstance(block_index, bool):
                block_index = None
            if block_index is not None:
                positions.update(
                    position
                    for position in bbox_index["page_to_blocks"].get(page, [])
                    if blocks[position]["block_index"] == block_index
                )

            bbox = region.get("bbox_2d")
            page_meta = context.bbox_page_meta.get(page)
            if not isinstance(bbox, list) or page_meta is None:
                continue
            page_width = page_meta.get("width")
            page_height = page_meta.get("height")
            if not page_width or not page_height:
                continue
            try:
                region_rect = bbox_to_rect(
                    bbox,
                    page_width=page_width,
                    page_height=page_height,
                )
            except ValueError:
                continue
            for position in bbox_index["page_to_blocks"].get(page, []):
                context.bbox_ownership_counts.block_overlap_checks += 1
                block = blocks[position]
                block_rect = scale_ocr_1000_bbox_to_page(
                    block["bbox_2d"],
                    page_width=page_width,
                    page_height=page_height,
                )
                if block_rect is None:
                    continue
                overlap_width = min(region_rect.x1, block_rect.x1) - max(
                    region_rect.x0, block_rect.x0
                )
                overlap_height = min(region_rect.y1, block_rect.y1) - max(
                    region_rect.y0, block_rect.y0
                )
                if overlap_width > 0 and overlap_height > 0:
                    positions.add(block["global_block_index"])
    return frozenset(positions)


def prepare_statement_ocr_ownership(context: ResolutionContext) -> None:
    """Prepare both directions of statement/OCR-block ownership exactly once."""

    if context.bbox_ownership_prepared:
        return

    positions_by_statement: dict[int, frozenset[int]] = {}
    owners_by_position: dict[int, list[int]] = {}
    for statement in context.statements:
        context.bbox_ownership_counts.statements_scanned += 1
        statement_index = statement["index"]
        positions = _compute_trusted_statement_block_positions(statement, context)
        positions_by_statement[statement_index] = positions
        for position in sorted(positions):
            owners_by_position.setdefault(position, []).append(statement_index)
            context.bbox_ownership_counts.ownership_links += 1

    context.statement_block_positions = positions_by_statement
    context.block_statement_owners = {
        position: tuple(owners) for position, owners in owners_by_position.items()
    }
    context.bbox_ownership_prepared = True


def _trusted_statement_block_positions(
    statement: Mapping[str, Any], context: ResolutionContext
) -> set[int]:
    prepare_statement_ocr_ownership(context)
    statement_index = statement.get("index")
    if not isinstance(statement_index, int) or isinstance(statement_index, bool):
        return set()
    return set(context.statement_block_positions.get(statement_index, ()))


def _bbox_owner_candidates(
    bbox_refs: Sequence[Mapping[str, Any]],
    *,
    context: ResolutionContext,
) -> list[int]:
    prepare_statement_ocr_ownership(context)
    return sorted(
        {
            owner
            for ref in bbox_refs
            if isinstance(ref.get("global_block_index"), int)
            for owner in context.block_statement_owners.get(
                int(ref["global_block_index"]), ()
            )
        }
    )


def _bbox_refs_at_positions(
    positions: Sequence[int],
    *,
    label: str,
    bbox_index: DocumentBboxIndex,
    anchor_global_index: int | None,
) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for position in positions:
        block = bbox_index["blocks"][position]
        refs.append(
            _bbox_snapshot(
                block,
                matched_equation_label=label,
                distance_to_anchor=(
                    abs(position - anchor_global_index)
                    if anchor_global_index is not None
                    else None
                ),
            )
        )
    return refs


def _geometry_for_known_owner(
    label: str,
    *,
    owner_index: int,
    context: ResolutionContext,
    excluded_positions: set[int],
    owner_anchor_index: int | None,
    near_window: int,
    equation_body: str | None = None,
) -> tuple[str, list[dict[str, Any]], int]:
    bbox_index = context.bbox_index
    if bbox_index is None:
        return "owner_marker_omitted", [], 0
    owner = context.statement_by_index.get(owner_index)
    if owner is None:
        return "owner_marker_omitted", [], 0
    owner_pages = _statement_pages(owner)
    trusted_owner_positions = _trusted_statement_block_positions(owner, context)
    for source, lookup in (
        ("owner_region_bbox_tag", bbox_index["tag_to_blocks"]),
        ("owner_region_bbox_paren", bbox_index["paren_eq_to_blocks"]),
    ):
        all_positions = list(lookup.get(label, []))
        positions = [
            position
            for position in all_positions
            if position not in excluded_positions
            and (
                position in trusted_owner_positions
                if trusted_owner_positions
                else bbox_index["blocks"][position]["page_index"] in owner_pages
                if owner_pages
                else owner_anchor_index is not None
                and abs(position - owner_anchor_index) <= near_window
            )
        ]
        if positions:
            occurrence_count = len(positions)
            if source == "owner_region_bbox_paren":
                formula_positions = [
                    position
                    for position in positions
                    if is_formula_classified_bbox_block(bbox_index["blocks"][position])
                ]
                if formula_positions:
                    positions = formula_positions
                else:
                    source = "owner_region_bbox_paren_text_mention"
            positions.sort(
                key=lambda position: (
                    abs(position - owner_anchor_index)
                    if owner_anchor_index is not None
                    else 10**9,
                    position,
                )
            )
            return (
                source,
                _bbox_refs_at_positions(
                    positions[:1],
                    label=label,
                    bbox_index=bbox_index,
                    anchor_global_index=owner_anchor_index,
                ),
                occurrence_count,
            )
    body_norm = normalize_statement_text(equation_body or "")
    if body_norm:
        scoped_positions = (
            sorted(trusted_owner_positions)
            if trusted_owner_positions
            else [
                block["global_block_index"]
                for block in bbox_index["blocks"]
                if block["global_block_index"] not in excluded_positions
                and block["label"] == "formula"
                and (
                    block["page_index"] in owner_pages
                    if owner_pages
                    else owner_anchor_index is not None
                    and abs(block["global_block_index"] - owner_anchor_index)
                    <= near_window
                )
            ]
        )
        body_matches: list[tuple[tuple[int, ...], dict[str, float]]] = []
        scoped_set = set(scoped_positions) - excluded_positions
        for window in prepare_statement_bbox_windows(
            bbox_index,
            max_block_span=3,
        ):
            positions = window.block_positions
            if not set(positions) <= scoped_set:
                continue
            blocks = [bbox_index["blocks"][position] for position in positions]
            if any(block["label"] != "formula" for block in blocks):
                continue
            scores = score_statements(body_norm, window.norm)
            if body_norm == window.norm or (
                scores.token_set_ratio >= 88.0 and scores.partial_ratio >= 92.0
            ):
                body_matches.append((positions, scores.as_dict(precision=4)))
        if body_matches:
            body_matches.sort(
                key=lambda item: (
                    -item[1]["token_set_ratio"],
                    -item[1]["partial_ratio"],
                    abs(item[1]["len_ratio"] - 1.0),
                    len(item[0]),
                    item[0],
                )
            )
            matched_positions, match_score = body_matches[0]
            return (
                "owner_region_equation_body",
                [
                    _bbox_snapshot(
                        bbox_index["blocks"][position],
                        matched_equation_label=label,
                        distance_to_anchor=(
                            abs(position - owner_anchor_index)
                            if owner_anchor_index is not None
                            else None
                        ),
                        match_score=match_score,
                    )
                    for position in matched_positions
                ],
                len(body_matches),
            )
    return "owner_marker_omitted", [], 0


def _structural_bbox_fallback(
    label: str,
    *,
    context: ResolutionContext,
    source_anchor_indices: Sequence[int],
    excluded_positions: set[int],
    global_fallback: bool,
    near_window: int,
) -> tuple[str, list[dict[str, Any]], int, bool]:
    bbox_index = context.bbox_index
    if bbox_index is None:
        return "unmatched", [], 0, False
    primary_anchor = source_anchor_indices[0] if source_anchor_indices else None

    for kind, lookup in (
        ("tag", bbox_index["tag_to_blocks"]),
        ("paren", bbox_index["paren_eq_to_blocks"]),
    ):
        positions = [
            position
            for position in lookup.get(label, [])
            if position not in excluded_positions
            and any(
                abs(position - anchor) <= near_window
                for anchor in source_anchor_indices
            )
        ]
        if positions:
            occurrence_count = len(positions)
            if kind == "paren":
                formula_positions = [
                    position
                    for position in positions
                    if is_formula_classified_bbox_block(bbox_index["blocks"][position])
                ]
                if formula_positions:
                    positions = formula_positions
                else:
                    kind = "paren_text_mention"
            preceding = (
                [position for position in positions if position <= primary_anchor]
                if primary_anchor is not None
                else []
            )
            selected = max(preceding) if preceding else min(positions)
            direction = "preceding" if preceding else "following"
            source = f"near_bbox_{kind}_{direction}"
            return (
                source,
                _bbox_refs_at_positions(
                    [selected],
                    label=label,
                    bbox_index=bbox_index,
                    anchor_global_index=primary_anchor,
                ),
                occurrence_count,
                False,
            )
    if not global_fallback:
        return "unmatched", [], 0, False

    for kind, lookup in (
        ("tag", bbox_index["tag_to_blocks"]),
        ("paren", bbox_index["paren_eq_to_blocks"]),
    ):
        positions = [
            position
            for position in lookup.get(label, [])
            if position not in excluded_positions
        ]
        if not positions:
            continue
        occurrence_count = len(positions)
        if kind == "paren":
            formula_positions = [
                position
                for position in positions
                if is_formula_classified_bbox_block(bbox_index["blocks"][position])
            ]
            if formula_positions:
                positions = formula_positions
            else:
                kind = "paren_text_mention"
        if len(positions) == 1:
            source = f"global_unique_bbox_{kind}"
            selected = positions[0]
        else:
            preceding = (
                [position for position in positions if position <= primary_anchor]
                if primary_anchor is not None
                else []
            )
            if preceding:
                selected = max(preceding)
                source = f"global_preceding_bbox_{kind}"
            else:
                selected = min(
                    positions,
                    key=lambda position: (
                        abs(position - primary_anchor)
                        if primary_anchor is not None
                        else 10**9,
                        position,
                    ),
                )
                source = f"global_block_distance_bbox_{kind}"
        return (
            source,
            _bbox_refs_at_positions(
                [selected],
                label=label,
                bbox_index=bbox_index,
                anchor_global_index=primary_anchor,
            ),
            occurrence_count,
            True,
        )
    return "unmatched", [], 0, False


def _link_equation_reference(
    ref_copy: dict[str, Any],
    *,
    statement: InternalReferenceResolverStatementPayload,
    context: ResolutionContext,
    stats: ResolutionStats,
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
    allow_statement_links: bool,
    locate_geometry: bool = True,
) -> list[int]:
    """Resolve semantic ownership first, then independently locate geometry."""
    stats.record_equation_reference()

    raw_labels = ref_copy.get("equation_labels")
    normalized_labels: list[str] = []
    seen_labels: set[str] = set()
    raw_mention_locator = parse_equation_locator(
        ref_copy.get("group_member_raw") or ref_copy.get("raw"),
        equation_typed=True,
    )
    if isinstance(raw_labels, list):
        for raw_label in raw_labels:
            locator = parse_equation_locator(raw_label, equation_typed=True)
            if locator is None or locator.canonical_label in seen_labels:
                continue
            if (
                raw_mention_locator is not None
                and raw_mention_locator.canonical_label == locator.canonical_label
            ):
                locator = raw_mention_locator
            seen_labels.add(locator.canonical_label)
            normalized_labels.append(locator.canonical_label)
            stats.record_equation_locator(locator.surface_kind)

    tex_target = ref_copy.pop("_tex_equation_target", None)
    tex_target_payload = dict(tex_target) if isinstance(tex_target, Mapping) else None
    if tex_target_payload is not None:
        display_label = tex_target_payload.get("display_label")
        locator = parse_equation_locator(display_label, equation_typed=True)
        if locator is not None and locator.canonical_label not in seen_labels:
            seen_labels.add(locator.canonical_label)
            normalized_labels.append(locator.canonical_label)
            stats.record_equation_locator(locator.surface_kind)

    search_mode = (
        "semantic_only"
        if not locate_geometry
        else "owner_region_then_structural_global"
        if bbox_global_fallback
        else "owner_region_then_near"
    )

    if not normalized_labels and tex_target_payload is None:
        stats.record_equation_reference_unresolved()
        semantic = EquationSemanticResolution(
            status="unresolved",
            method="locator_unavailable",
        )
        geometry = EquationGeometryResolution(exactness="none", method="not_searched")
        stats.record_equation_semantic(semantic.method, status=semantic.status)
        stats.record_equation_geometry(
            method=geometry.method,
            exactness=geometry.exactness,
            status=geometry.status,
        )
        ref_copy["equation_link"] = EquationLink.unresolved(
            equation_labels=normalized_labels,
            search_mode=search_mode,
            semantic_resolution=semantic,
            geometry_resolution=geometry,
        ).to_compatibility_payload()
        return []

    stats.record_equation_labels(len(normalized_labels))

    statement_index = statement["index"]
    document_bbox_index = context.bbox_index if locate_geometry else None
    anchors: list[dict[str, Any]] = []
    if document_bbox_index is not None:
        if statement_index not in context.anchor_cache:
            context.anchor_cache[statement_index] = _statement_anchor_candidates(
                statement,
                context,
                topk=bbox_anchor_topk,
            )
        anchors = context.anchor_cache.get(statement_index, [])

    source_anchor_indices = [
        int(anchor["anchor_global_block_index"])
        for anchor in anchors
        if isinstance(anchor.get("anchor_global_block_index"), int)
    ]
    excluded_positions: set[int] = set()
    if document_bbox_index is not None:
        excluded_positions.update(
            _trusted_statement_block_positions(statement, context)
        )
    if document_bbox_index is not None and anchors:
        max_index = len(document_bbox_index["blocks"]) - 1
        # Only the best prose span is source evidence. Lower-ranked anchors still
        # inform locality, but excluding all of them can erase a real target.
        for anchor in anchors[:1]:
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
                excluded_positions.add(pos)

    semantic: EquationSemanticResolution
    owner_index: int | None = None
    target_identity: dict[str, Any] | None = None
    if tex_target_payload is not None:
        raw_owner = tex_target_payload.get("owner_statement_index")
        if (
            isinstance(raw_owner, int)
            and not isinstance(raw_owner, bool)
            and raw_owner in context.statement_by_index
            and allow_statement_links
        ):
            owner_index = raw_owner
            method = "tex_aux_equation_owner"
            status = "resolved_owner"
        else:
            method = "tex_aux_equation_target"
            status = "resolved_target"
        target_identity = {
            key: tex_target_payload.get(key)
            for key in (
                "target_id",
                "semantic_id",
                "source_label",
                "display_label",
                "provenance",
                "raw_tex",
                "content_excerpt",
            )
            if tex_target_payload.get(key) is not None
        }
        semantic = EquationSemanticResolution(
            status=status,
            method=method,
            owner_statement_index=owner_index,
            owner_statement_id=(
                str(tex_target_payload["owner_statement_id"])
                if tex_target_payload.get("owner_statement_id") is not None
                else None
            ),
            target_identity=target_identity,
        )
    else:
        registry_candidates = [
            index
            for label in normalized_labels
            for index in context.equation_statement_registry.get(label, [])
        ]
        if registry_candidates and allow_statement_links:
            owner_index, alternatives, _locality, _locality_selected = (
                _select_owner_candidate(
                    registry_candidates,
                    source_statement=statement,
                    context=context,
                    raw_reference=ref_copy.get("raw"),
                )
            )
            semantic = EquationSemanticResolution(
                status="resolved_owner",
                method="exact_statement_equation_registry",
                owner_statement_index=owner_index,
                alternatives=tuple(alternatives),
            )
        else:
            semantic = EquationSemanticResolution(
                status="unresolved",
                method="semantic_owner_not_found",
            )

    linked_bbox_refs: list[dict[str, Any]] = []
    geometry_source = "unmatched"
    geometry_occurrence_count = 0
    geometry_global_fallback = False

    for label in normalized_labels:
        bbox_refs: list[dict[str, Any]] = []
        source = "unmatched"
        occurrence_count = 0
        used_global = False
        if document_bbox_index is not None and owner_index is not None:
            owner_anchor_index: int | None = None
            owner_statement = context.statement_by_index.get(owner_index)
            if owner_statement is not None and owner_index not in context.anchor_cache:
                context.anchor_cache[owner_index] = _statement_anchor_candidates(
                    owner_statement,
                    context,
                    topk=bbox_anchor_topk,
                )
            owner_anchors = context.anchor_cache.get(owner_index, [])
            if owner_anchors:
                raw_anchor = owner_anchors[0].get("anchor_global_block_index")
                if isinstance(raw_anchor, int):
                    owner_anchor_index = raw_anchor
            source, bbox_refs, occurrence_count = _geometry_for_known_owner(
                label,
                owner_index=owner_index,
                context=context,
                excluded_positions=excluded_positions,
                owner_anchor_index=owner_anchor_index,
                near_window=bbox_near_window,
                equation_body=(
                    str(target_identity.get("content_excerpt") or "")
                    if target_identity is not None
                    else None
                ),
            )
        elif document_bbox_index is not None:
            source, bbox_refs, occurrence_count, used_global = (
                _structural_bbox_fallback(
                    label,
                    context=context,
                    source_anchor_indices=source_anchor_indices,
                    excluded_positions=excluded_positions,
                    global_fallback=bbox_global_fallback,
                    near_window=bbox_near_window,
                )
            )

        if bbox_refs:
            if source.startswith("near_bbox"):
                stats.record_equation_label_near_bbox()
            elif source.startswith("global_"):
                stats.record_equation_label_global_bbox()

            if (
                owner_index is None
                and allow_statement_links
                and document_bbox_index is not None
                and "paren_text_mention" not in source
            ):
                region_candidates = _bbox_owner_candidates(
                    bbox_refs,
                    context=context,
                )
                if region_candidates:
                    owner_index, alternatives, _locality, _locality_selected = (
                        _select_owner_candidate(
                            region_candidates,
                            source_statement=statement,
                            context=context,
                            raw_reference=ref_copy.get("raw"),
                        )
                    )
                    semantic = EquationSemanticResolution(
                        status="resolved_owner",
                        method=(
                            "ocr_tag_owner_region"
                            if "tag" in source
                            else "ocr_formula_label_owner_region"
                        ),
                        owner_statement_index=owner_index,
                        alternatives=tuple(alternatives),
                    )

            if (
                owner_index is None
                and allow_statement_links
                and document_bbox_index is not None
            ):
                association_candidates: list[tuple[int, dict[str, float]]] = []
                for bbox_ref in bbox_refs:
                    match_idx, match_score = _associate_bbox_to_statement(
                        bbox_ref,
                        referring_statement_index=statement_index,
                        statements=context.statements,
                        statement_norms=context.statement_norms,
                        bbox_index=document_bbox_index,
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
                    semantic = EquationSemanticResolution(
                        status="ambiguous",
                        method=(
                            "global_fuzzy_ocr_context_owner_suggestion"
                            if used_global
                            else "fuzzy_ocr_context_owner_suggestion"
                        ),
                        alternatives=tuple(
                            {
                                "owner_statement_index": candidate_index,
                                "match_score": match_score,
                            }
                            for candidate_index, match_score in association_candidates
                        ),
                    )

        if semantic.method == "exact_statement_equation_registry":
            stats.record_equation_label_statement_fallback()
            if not bbox_refs:
                source = "statement_equations_fallback"

        if source == "unmatched":
            stats.record_equation_label_unmatched()

        linked_bbox_refs.extend(bbox_refs)
        if bbox_refs and not linked_bbox_refs[: -len(bbox_refs)]:
            geometry_source = source
            geometry_occurrence_count = occurrence_count or len(bbox_refs)
            geometry_global_fallback = used_global

    if owner_index is not None and semantic.owner_statement_index != owner_index:
        semantic = replace(
            semantic,
            owner_statement_index=owner_index,
            status="resolved_owner",
        )
    stats.record_equation_semantic(
        semantic.method,
        status=semantic.status,
        duplicate=bool(semantic.alternatives),
    )

    owner_regions = (
        _statement_owner_regions(context.statement_by_index[owner_index])
        if owner_index is not None and owner_index in context.statement_by_index
        else []
    )
    deduped_bbox_refs = _dedupe_bbox_refs(linked_bbox_refs)
    if deduped_bbox_refs:
        text_mention_geometry = "paren_text_mention" in geometry_source
        geometry = EquationGeometryResolution(
            exactness=(
                "inferred_bbox"
                if geometry_source == "owner_region_equation_body"
                or text_mention_geometry
                else "exact_bbox"
            ),
            method=geometry_source,
            bbox_refs=tuple(deduped_bbox_refs),
            label_occurrence_count=geometry_occurrence_count,
            status="suggested" if text_mention_geometry else None,
        )
    elif owner_index is not None and owner_regions:
        geometry = EquationGeometryResolution(
            exactness="owner_region",
            method="owner_region_marker_omitted",
            owner_regions=tuple(owner_regions),
            marker_omitted=True,
        )
    else:
        geometry = EquationGeometryResolution(
            exactness="none",
            method=(
                "geometry_disabled" if not locate_geometry else "geometry_not_found"
            ),
            marker_omitted=owner_index is not None,
        )
    stats.record_equation_geometry(
        method=geometry.method,
        exactness=geometry.exactness,
        status=geometry.status,
        marker_omitted=geometry.marker_omitted,
        global_fallback=geometry_global_fallback,
    )

    sorted_statement_indices = [owner_index] if owner_index is not None else []
    if sorted_statement_indices:
        equation_link = EquationLink.linked_statement(
            equation_labels=normalized_labels,
            search_mode=search_mode,
            semantic_resolution=semantic,
            geometry_resolution=geometry,
        )
        stats.record_equation_reference_linked_statement()
    elif semantic.status == "resolved_target":
        equation_link = EquationLink.linked_equation(
            equation_labels=normalized_labels,
            search_mode=search_mode,
            semantic_resolution=semantic,
            geometry_resolution=geometry,
        )
        stats.record_equation_reference_linked_target_only()
    elif deduped_bbox_refs and geometry.status == "resolved":
        equation_link = EquationLink.linked_bbox_only(
            equation_labels=normalized_labels,
            search_mode=search_mode,
            semantic_resolution=semantic,
            geometry_resolution=geometry,
        )
        stats.record_equation_reference_linked_bbox_only()
    else:
        equation_link = EquationLink.unresolved(
            equation_labels=normalized_labels,
            search_mode=search_mode,
            semantic_resolution=semantic,
            geometry_resolution=geometry,
        )
        stats.record_equation_reference_unresolved()

    ref_copy["equation_link"] = equation_link.to_compatibility_payload()
    return sorted_statement_indices
