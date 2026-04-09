from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from doc_processing.statement_verifier.normalize import normalize_statement_text
from doc_processing.statement_verifier.scoring import score_statements

from .pdf_line_index import normalize_geometry_match_text
from .statement_offsets import find_statement_start_offset

HIGHLIGHT_TOKEN_SET_MIN = 70.0
HIGHLIGHT_PARTIAL_MIN = 84.0
HIGHLIGHT_COMPOSITE_MIN = 72.0
LINE_HIGHLIGHT_TOKEN_SET_MIN = 64.0
LINE_HIGHLIGHT_PARTIAL_MIN = 76.0
LINE_HIGHLIGHT_COMPOSITE_MIN = 66.0
LINE_REGION_MARGIN_RATIO = 0.01
LINE_REGION_MIN_OVERLAP = 0.6


@dataclass(frozen=True, slots=True)
class DocumentRegionSpan:
    start: int
    end: int
    region: dict[str, Any]


def _region_sort_key(region: dict[str, Any]) -> tuple[int, int, int]:
    return (
        region.get("page_index", -1),
        region.get("global_block_index", -1),
        region.get("global_line_index", -1),
        region.get("block_index", -1),
        region.get("line_index", -1),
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


def line_to_region(line: dict[str, Any]) -> dict[str, Any]:
    return {
        "page_index": line["page_index"],
        "block_index": line["block_index"],
        "line_index": line["line_index"],
        "global_line_index": line["global_line_index"],
        "bbox_2d": line.get("bbox_2d"),
        "polygon": line.get("polygon"),
        "text_excerpt": line.get("text", "")[:220],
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
                region.get("line_index"),
                region.get("global_line_index"),
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(region)

    merged.sort(key=_region_sort_key)
    return merged


def _build_document_region_spans(
    document_markdown: str,
    bbox_index: dict[str, Any] | None,
) -> list[DocumentRegionSpan]:
    if not document_markdown or not bbox_index:
        return []

    spans: list[DocumentRegionSpan] = []
    cursor = 0

    for block in bbox_index.get("blocks", []):
        if not isinstance(block, dict):
            continue
        content = block.get("content")
        if not isinstance(content, str) or not content.strip():
            continue

        start = find_statement_start_offset(document_markdown, content, start_at=cursor)
        if start is None:
            continue

        end = start + len(content)
        cursor = max(cursor, end)
        spans.append(DocumentRegionSpan(start=start, end=end, region=block_to_region(block)))

    return spans


def _bbox_to_tuple(
    bbox: Any,
    *,
    page_width: float | None = None,
    page_height: float | None = None,
) -> tuple[float, float, float, float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None

    if (
        page_width
        and page_height
        and page_width > 1.0
        and page_height > 1.0
        and max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.5
    ):
        x0 *= page_width
        x1 *= page_width
        y0 *= page_height
        y1 *= page_height

    left, right = sorted((x0, x1))
    top, bottom = sorted((y0, y1))
    return left, top, right, bottom


def _expand_rect(
    rect: tuple[float, float, float, float],
    *,
    page_width: float,
    page_height: float,
    margin_ratio: float = LINE_REGION_MARGIN_RATIO,
) -> tuple[float, float, float, float]:
    margin_x = max(1.0, page_width * margin_ratio)
    margin_y = max(1.0, page_height * margin_ratio)
    return (
        max(0.0, rect[0] - margin_x),
        max(0.0, rect[1] - margin_y),
        min(page_width, rect[2] + margin_x),
        min(page_height, rect[3] + margin_y),
    )


def _rect_intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def _center_inside(
    rect: tuple[float, float, float, float],
    container: tuple[float, float, float, float],
) -> bool:
    cx = (rect[0] + rect[2]) / 2.0
    cy = (rect[1] + rect[3]) / 2.0
    return container[0] <= cx <= container[2] and container[1] <= cy <= container[3]


def _line_spatial_score(
    line_bbox: tuple[float, float, float, float],
    region_bbox: tuple[float, float, float, float],
) -> float:
    line_area = max((line_bbox[2] - line_bbox[0]) * (line_bbox[3] - line_bbox[1]), 1e-6)
    overlap = _rect_intersection_area(line_bbox, region_bbox)
    overlap_ratio = overlap / line_area
    center_bonus = 1.0 if _center_inside(line_bbox, region_bbox) else 0.0
    return max(overlap_ratio, center_bonus)


def _page_meta_by_index(pdf_line_index: dict[str, Any] | None) -> dict[int, dict[str, float]]:
    if not pdf_line_index:
        return {}
    return {
        int(page["page_index"]): {
            "width": float(page["width"]),
            "height": float(page["height"]),
        }
        for page in pdf_line_index.get("pages", [])
        if isinstance(page, dict)
        and isinstance(page.get("page_index"), int)
        and page.get("width") is not None
        and page.get("height") is not None
    }


def _candidate_line_groups(
    pdf_line_index: dict[str, Any] | None,
    bbox_regions: list[dict[str, Any]],
) -> tuple[list[list[dict[str, Any]]], dict[int, float]]:
    if not pdf_line_index or not bbox_regions:
        return [], {}

    lines: list[dict[str, Any]] = pdf_line_index.get("lines", [])
    page_to_lines: dict[int, list[int]] = pdf_line_index.get("page_to_lines", {})
    page_meta = _page_meta_by_index(pdf_line_index)

    region_boxes_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    for region in bbox_regions:
        page_index = region.get("page_index")
        if not isinstance(page_index, int):
            continue
        page = page_meta.get(page_index)
        if page is None:
            continue
        raw_bbox = _bbox_to_tuple(
            region.get("bbox_2d"),
            page_width=page["width"],
            page_height=page["height"],
        )
        if raw_bbox is None:
            continue
        region_boxes_by_page.setdefault(page_index, []).append(
            _expand_rect(raw_bbox, page_width=page["width"], page_height=page["height"])
        )

    if not region_boxes_by_page:
        return [], {}

    accepted_groups: list[list[dict[str, Any]]] = []
    spatial_scores: dict[int, float] = {}

    for page_index in sorted(region_boxes_by_page):
        page_line_ids = page_to_lines.get(page_index, [])
        current_group: list[dict[str, Any]] = []
        previous_line_id: int | None = None

        for line_id in page_line_ids:
            line = lines[line_id]
            line_bbox = _bbox_to_tuple(line.get("bbox_2d"))
            if line_bbox is None:
                if current_group:
                    accepted_groups.append(current_group)
                    current_group = []
                previous_line_id = None
                continue

            best_spatial = max(
                (_line_spatial_score(line_bbox, region_bbox) for region_bbox in region_boxes_by_page[page_index]),
                default=0.0,
            )
            if best_spatial < LINE_REGION_MIN_OVERLAP:
                if current_group:
                    accepted_groups.append(current_group)
                    current_group = []
                previous_line_id = None
                continue

            spatial_scores[line_id] = best_spatial
            if previous_line_id is not None and line_id != previous_line_id + 1 and current_group:
                accepted_groups.append(current_group)
                current_group = []
            current_group.append(line)
            previous_line_id = line_id

        if current_group:
            accepted_groups.append(current_group)

    return accepted_groups, spatial_scores


def match_text_to_line_regions(
    text: str,
    pdf_line_index: dict[str, Any] | None,
    *,
    bbox_regions: list[dict[str, Any]],
    topk: int,
) -> list[dict[str, Any]]:
    if not pdf_line_index or not bbox_regions:
        return []

    query_norm = normalize_geometry_match_text(text)
    if not query_norm:
        return []

    candidate_groups, spatial_scores = _candidate_line_groups(pdf_line_index, bbox_regions)
    if not candidate_groups:
        return []

    query_token_count = max(1, len(query_norm.split()))
    max_line_span = min(12, max(2, query_token_count // 6 + 3))
    candidates: list[dict[str, Any]] = []

    for group in candidate_groups:
        size = len(group)
        for start in range(size):
            for span_len in range(1, min(max_line_span, size - start) + 1):
                lines = group[start : start + span_len]
                candidate_text = "\n".join(str(line.get("text") or "") for line in lines)
                candidate_norm = normalize_geometry_match_text(candidate_text)
                if not candidate_norm:
                    continue

                scores = score_statements(query_norm, candidate_norm)
                if not (
                    scores.token_set_ratio >= LINE_HIGHLIGHT_TOKEN_SET_MIN
                    or scores.partial_ratio >= LINE_HIGHLIGHT_PARTIAL_MIN
                    or scores.composite >= LINE_HIGHLIGHT_COMPOSITE_MIN
                ):
                    continue

                line_score = sum(spatial_scores.get(line["global_line_index"], 0.0) for line in lines) / len(lines)
                final_score = 0.7 * scores.composite + 30.0 * line_score - 1.5 * (len(lines) - 1)
                candidates.append(
                    {
                        "match_score": scores.as_dict(precision=4),
                        "final_score": round(final_score, 4),
                        "regions": [line_to_region(line) for line in lines],
                    }
                )

    if not candidates:
        return []

    candidates.sort(
        key=lambda item: (
            -item["final_score"],
            -item["match_score"]["composite"],
            -item["match_score"]["token_set_ratio"],
            -item["match_score"]["partial_ratio"],
            len(item["regions"]),
            item["regions"][0]["global_line_index"],
        )
    )
    selected = candidates[: max(1, topk)]
    if not selected:
        return []
    return merge_regions(candidate["regions"] for candidate in selected)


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


class LayoutRegionResolver:
    def __init__(
        self,
        *,
        document_markdown: str,
        bbox_index: dict[str, Any] | None,
        pdf_line_index: dict[str, Any] | None = None,
    ) -> None:
        self.document_markdown = document_markdown
        self.bbox_index = bbox_index
        self.pdf_line_index = pdf_line_index
        self.document_region_spans = _build_document_region_spans(document_markdown, bbox_index)

    def regions_for_text(
        self,
        text: str,
        *,
        max_block_span: int,
        topk: int,
    ) -> list[dict[str, Any]]:
        return match_text_to_regions(
            text,
            self.bbox_index,
            max_block_span=max_block_span,
            topk=topk,
        )

    def regions_for_span(
        self,
        start: int | None,
        end: int | None,
        *,
        fallback_text: str = "",
        max_block_span: int,
        topk: int,
    ) -> list[dict[str, Any]]:
        if (
            isinstance(start, int)
            and isinstance(end, int)
            and 0 <= start < end <= len(self.document_markdown)
        ):
            overlapping = [
                item.region
                for item in self.document_region_spans
                if item.start < end and item.end > start
            ]
            if overlapping:
                return merge_regions([overlapping])

            if not fallback_text:
                fallback_text = self.document_markdown[start:end]

        if not fallback_text:
            return []

        return self.regions_for_text(
            fallback_text,
            max_block_span=max_block_span,
            topk=topk,
        )

    def line_regions_for_span(
        self,
        start: int | None,
        end: int | None,
        *,
        fallback_text: str = "",
        bbox_regions: list[dict[str, Any]] | None = None,
        topk: int = 1,
    ) -> list[dict[str, Any]]:
        if bbox_regions is None:
            bbox_regions = self.regions_for_span(
                start,
                end,
                fallback_text=fallback_text,
                max_block_span=1,
                topk=1,
            )

        if not bbox_regions:
            return []

        if not fallback_text and isinstance(start, int) and isinstance(end, int):
            if 0 <= start < end <= len(self.document_markdown):
                fallback_text = self.document_markdown[start:end]

        if not fallback_text:
            return []

        return match_text_to_line_regions(
            fallback_text,
            self.pdf_line_index,
            bbox_regions=bbox_regions,
            topk=topk,
        )
