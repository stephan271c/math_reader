from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
from app.repositories.documents import DocumentsRepository
from app.schemas.selection import SelectionPageRequest
from doc_processing.document_pipeline.selection_alignment import (
    SELECTION_ALIGNMENT_VERSION,
    build_selection_alignment_index,
    selection_alignment_is_current,
)
from doc_processing.document_pipeline.pdf_line_index import normalize_geometry_match_text

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")
_RAW_EDGE_MIN_MATCH_TOKENS = 3
_RAW_EDGE_MAX_MATCH_TOKENS = 24
_LOW_CONFIDENCE_RAW_FALLBACK_SCORE = 0.25
_RELATED_RAW_SELECTION_MIN_SCORE = 0.55


def _normalize_text(value: str) -> str:
    return _WHITESPACE_RE.sub(" ", value).strip().lower()


def _compact_normalized_text(value: str) -> str:
    return normalize_geometry_match_text(value).replace(" ", "")


def _selection_text_is_related(
    *,
    raw_text: str,
    result_text: str,
    text_match_score: float,
) -> bool:
    raw_normalized = _normalize_text(raw_text)
    result_normalized = _normalize_text(result_text)
    if not raw_normalized or not result_normalized:
        return True
    if raw_normalized in result_normalized or result_normalized in raw_normalized:
        return True

    raw_compact = _compact_normalized_text(raw_text)
    result_compact = _compact_normalized_text(result_text)
    if not raw_compact or not result_compact:
        return True
    if raw_compact in result_compact or result_compact in raw_compact:
        return True

    return text_match_score >= _RELATED_RAW_SELECTION_MIN_SCORE


@dataclass(frozen=True, slots=True)
class _ComparisonToken:
    value: str
    start: int
    end: int


def _comparison_tokens(value: str) -> list[_ComparisonToken]:
    tokens: list[_ComparisonToken] = []
    for match in re.finditer(r"\S+", value):
        normalized = normalize_geometry_match_text(match.group(0))
        for part in normalized.split():
            if part:
                tokens.append(_ComparisonToken(part, match.start(), match.end()))
    return tokens


def _minimum_edge_match_tokens(result_token_count: int) -> int:
    return min(_RAW_EDGE_MIN_MATCH_TOKENS, max(1, result_token_count))


def _find_result_prefix_in_raw(
    raw_tokens: list[_ComparisonToken],
    result_tokens: list[_ComparisonToken],
) -> tuple[int, int] | None:
    if not raw_tokens or not result_tokens:
        return None

    min_len = _minimum_edge_match_tokens(len(result_tokens))
    max_len = min(_RAW_EDGE_MAX_MATCH_TOKENS, len(result_tokens), len(raw_tokens))
    if max_len < min_len:
        return None

    result_values = [token.value for token in result_tokens]
    raw_values = [token.value for token in raw_tokens]
    best: tuple[int, int] | None = None
    for length in range(max_len, min_len - 1, -1):
        needle = result_values[:length]
        max_start = len(raw_values) - length
        for raw_start in range(0, max_start + 1):
            if raw_values[raw_start : raw_start + length] == needle:
                return raw_start, raw_start + length
    return best


def _find_result_suffix_in_raw(
    raw_tokens: list[_ComparisonToken],
    result_tokens: list[_ComparisonToken],
) -> tuple[int, int] | None:
    if not raw_tokens or not result_tokens:
        return None

    min_len = _minimum_edge_match_tokens(len(result_tokens))
    max_len = min(_RAW_EDGE_MAX_MATCH_TOKENS, len(result_tokens), len(raw_tokens))
    if max_len < min_len:
        return None

    result_values = [token.value for token in result_tokens]
    raw_values = [token.value for token in raw_tokens]
    for length in range(max_len, min_len - 1, -1):
        needle = result_values[-length:]
        max_start = len(raw_values) - length
        for raw_start in range(max_start, -1, -1):
            if raw_values[raw_start : raw_start + length] == needle:
                return raw_start, raw_start + length
    return None


def _join_selection_parts(parts: list[str]) -> str:
    return " ".join(part.strip() for part in parts if part.strip())


def _preserve_raw_selection_edges(
    *,
    raw_text: str,
    result_text: str,
    text_match_score: float,
) -> tuple[str, bool, bool]:
    """Return text that is never narrower than a reliable raw PDF selection.

    The alignment index may map only the middle of a selected physical line. In
    that case the aligned markdown is useful, but the user-selected raw prefix
    or suffix must remain visible and available to the chat turn.
    """
    if not raw_text.strip() or not result_text.strip():
        return result_text, False, False

    raw_tokens = _comparison_tokens(raw_text)
    result_tokens = _comparison_tokens(result_text)
    if not raw_tokens or not result_tokens:
        return result_text, False, False

    prefix_match = _find_result_prefix_in_raw(raw_tokens, result_tokens)
    suffix_match = _find_result_suffix_in_raw(raw_tokens, result_tokens)
    prefix = ""
    suffix = ""

    if prefix_match is not None:
        raw_start, _raw_end = prefix_match
        if raw_start > 0:
            prefix = raw_text[: raw_tokens[raw_start].start]

    if suffix_match is not None:
        _raw_start, raw_end = suffix_match
        if raw_end < len(raw_tokens):
            suffix = raw_text[raw_tokens[raw_end - 1].end :]

    if prefix or suffix:
        return _join_selection_parts([prefix, result_text, suffix]), True, False

    if prefix_match is None and suffix_match is None and (
        text_match_score < _LOW_CONFIDENCE_RAW_FALLBACK_SCORE
        or not _selection_text_is_related(
            raw_text=raw_text,
            result_text=result_text,
            text_match_score=text_match_score,
        )
    ):
        return raw_text, False, True

    return result_text, False, False


def _rect_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    intersection = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((ax1 - ax0) * (ay1 - ay0), 1e-6)
    area_b = max((bx1 - bx0) * (by1 - by0), 1e-6)
    return intersection / min(area_a, area_b)


def _center_inside_rect(
    line_bbox: list[float],
    sel_rect: tuple[float, float, float, float],
) -> bool:
    """Return True if the center of *line_bbox* lies inside *sel_rect*."""
    if not line_bbox or len(line_bbox) != 4:
        return False
    cx = (line_bbox[0] + line_bbox[2]) / 2.0
    cy = (line_bbox[1] + line_bbox[3]) / 2.0
    return sel_rect[0] <= cx <= sel_rect[2] and sel_rect[1] <= cy <= sel_rect[3]


def _line_overlap_ratio(
    line_bbox: list[float],
    sel_rect: tuple[float, float, float, float],
) -> float:
    if not line_bbox or len(line_bbox) != 4:
        return 0.0
    return _rect_overlap(
        (line_bbox[0], line_bbox[1], line_bbox[2], line_bbox[3]),
        sel_rect,
    )


_LINE_OVERLAP_THRESHOLD = 0.15


# ---------------------------------------------------------------------------
# Cached alignment resolver
# ---------------------------------------------------------------------------


def _resolve_from_alignment_index(
    *,
    alignment: dict[str, Any],
    pages: list[SelectionPageRequest],
    raw_text: str,
    markdown_text: str | None = None,
) -> dict[str, Any] | None:
    """Resolve selection geometry through the cached line alignment index."""
    lines = alignment.get("lines", [])

    if not isinstance(lines, list) or not lines:
        return None

    page_rects: dict[int, list[tuple[float, float, float, float]]] = {}
    for page in pages:
        rects: list[tuple[float, float, float, float]] = []
        for r in page.rects:
            x0, y0 = min(r.x0, r.x1), min(r.y0, r.y1)
            x1, y1 = max(r.x0, r.x1), max(r.y0, r.y1)
            rects.append((x0, y0, x1, y1))
        if rects:
            page_rects[page.page_index] = rects

    if not page_rects:
        return None

    selected_lines: list[dict[str, Any]] = []
    for line in lines:
        if not isinstance(line, dict):
            continue
        page_idx = line.get("page_index")
        if page_idx not in page_rects:
            continue
        bbox = line.get("bbox_2d")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue

        for sel_rect in page_rects[page_idx]:
            if _center_inside_rect(bbox, sel_rect) or _line_overlap_ratio(bbox, sel_rect) > _LINE_OVERLAP_THRESHOLD:
                selected_lines.append(line)
                break

    if not selected_lines:
        return None

    selected_lines.sort(
        key=lambda line: (
            line.get("page_index", -1),
            line.get("global_line_index", -1),
        )
    )

    result_parts: list[str] = []
    all_line_regions: list[dict[str, Any]] = []
    all_page_indices: set[int] = set()
    all_blocks_by_page: dict[int, list[int]] = {}
    source_starts: list[int] = []
    source_ends: list[int] = []
    matched_sentence_indices: list[int] = []
    matched_sentence_seen: set[int] = set()
    mapped_line_count = 0
    raw_line_count = 0

    fragments_by_line_id: dict[int, list[dict[str, Any]]] = {}

    def line_fragments(line: dict[str, Any]) -> list[dict[str, Any]]:
        cache_key = id(line)
        if cache_key in fragments_by_line_id:
            return fragments_by_line_id[cache_key]
        fragments = [
            fragment
            for fragment in line.get("markdown_fragments", [])
            if isinstance(fragment, dict) and str(fragment.get("text") or "").strip()
        ]
        fragments.sort(
            key=lambda fragment: (
                fragment.get("markdown_offsets", {}).get("start", 0),
                fragment.get("markdown_offsets", {}).get("end", 0),
            )
        )
        fragments_by_line_id[cache_key] = fragments
        return fragments

    def fragment_offsets(fragment: dict[str, Any]) -> tuple[int, int] | None:
        offsets = fragment.get("markdown_offsets", {})
        if not isinstance(offsets, dict):
            return None
        start = offsets.get("start")
        end = offsets.get("end")
        if not isinstance(start, int) or not isinstance(end, int) or start >= end:
            return None
        return start, end

    def grouped_selected_lines() -> list[list[dict[str, Any]]]:
        groups: list[list[dict[str, Any]]] = []
        for line in selected_lines:
            page_index = line.get("page_index")
            global_line_index = line.get("global_line_index")
            if not groups:
                groups.append([line])
                continue
            previous = groups[-1][-1]
            previous_page_index = previous.get("page_index")
            previous_global_line_index = previous.get("global_line_index")
            if (
                isinstance(page_index, int)
                and isinstance(global_line_index, int)
                and page_index == previous_page_index
                and isinstance(previous_global_line_index, int)
                and global_line_index == previous_global_line_index + 1
            ):
                groups[-1].append(line)
            else:
                groups.append([line])
        return groups

    def markdown_span_for_group(
        group: list[dict[str, Any]],
    ) -> tuple[int, int, int, int, list[dict[str, Any]]] | None:
        if not markdown_text:
            return None

        mapped_line_fragments: list[tuple[int, list[dict[str, Any]]]] = []
        for line_index, line in enumerate(group):
            fragments = [
                fragment
                for fragment in line_fragments(line)
                if fragment_offsets(fragment) is not None
            ]
            if fragments:
                mapped_line_fragments.append((line_index, fragments))

        if len(mapped_line_fragments) < 2:
            return None

        first_mapped_index = mapped_line_fragments[0][0]
        last_mapped_index = mapped_line_fragments[-1][0]
        bounded_fragments = [
            fragment
            for line_index, fragments in mapped_line_fragments
            if first_mapped_index <= line_index <= last_mapped_index
            for fragment in fragments
        ]
        offsets = [offset for fragment in bounded_fragments if (offset := fragment_offsets(fragment))]
        if not offsets or len(offsets) != len(bounded_fragments):
            return None

        start = min(offset[0] for offset in offsets)
        end = max(offset[1] for offset in offsets)
        if start < 0 or start >= end or end > len(markdown_text):
            return None

        fragment_chars = sum(offset[1] - offset[0] for offset in offsets)
        bounded_raw_chars = len(
            " ".join(
                str(line.get("text") or "").strip()
                for line in group[first_mapped_index : last_mapped_index + 1]
                if str(line.get("text") or "").strip()
            )
        )
        max_reasonable_span = max(1000, max(fragment_chars, bounded_raw_chars) * 4)
        if end - start > max_reasonable_span:
            return None

        return start, end, first_mapped_index, last_mapped_index, bounded_fragments

    def add_line_metadata(line: dict[str, Any]) -> None:
        page_index = line.get("page_index")
        block_index = line.get("block_index")
        if isinstance(page_index, int):
            all_page_indices.add(page_index)
            if isinstance(block_index, int):
                all_blocks_by_page.setdefault(page_index, []).append(block_index)

        line_region = {
            "page_index": page_index,
            "block_index": block_index,
            "line_index": line.get("line_index"),
            "global_line_index": line.get("global_line_index"),
            "bbox_2d": line.get("bbox_2d"),
            "polygon": line.get("polygon"),
            "text_excerpt": str(line.get("text") or line.get("text_excerpt") or "")[:220],
        }
        match_modes = line.get("match_modes")
        if isinstance(match_modes, list) and match_modes:
            line_region["match_modes"] = match_modes
        all_line_regions.append(line_region)

    def add_fragment_metadata(fragments: list[dict[str, Any]]) -> None:
        for fragment in fragments:
            offsets = fragment_offsets(fragment)
            if offsets is not None:
                source_starts.append(offsets[0])
                source_ends.append(offsets[1])

            sentence_ids = fragment.get("sentence_indices", [])
            if isinstance(sentence_ids, list):
                for sentence_id in sentence_ids:
                    if isinstance(sentence_id, int) and sentence_id not in matched_sentence_seen:
                        matched_sentence_seen.add(sentence_id)
                        matched_sentence_indices.append(sentence_id)

    for group in grouped_selected_lines():
        for line in group:
            add_line_metadata(line)

        group_span = markdown_span_for_group(group)
        if group_span is not None and markdown_text is not None:
            start, end, first_mapped_index, last_mapped_index, bounded_fragments = group_span
            for line in group[:first_mapped_index]:
                text = line.get("text", "")
                if text.strip():
                    raw_line_count += 1
                    result_parts.append(text)

            mapped_line_count += last_mapped_index - first_mapped_index + 1
            result_parts.append(markdown_text[start:end].strip())
            add_fragment_metadata(bounded_fragments)

            for line in group[last_mapped_index + 1 :]:
                text = line.get("text", "")
                if text.strip():
                    raw_line_count += 1
                    result_parts.append(text)
            continue

        for line in group:
            fragments = line_fragments(line)

            if fragments:
                mapped_line_count += 1
                result_parts.append(
                    " ".join(str(fragment.get("text") or "").strip() for fragment in fragments).strip()
                )
                add_fragment_metadata(fragments)
            else:
                text = line.get("text", "")
                if text.strip():
                    raw_line_count += 1
                    result_parts.append(text)

    result_text = " ".join(p.strip() for p in result_parts if p.strip())
    if not result_text:
        return None

    best_text_score = 0.0
    if raw_text.strip():
        best_text_score = SequenceMatcher(
            None, _normalize_text(raw_text), _normalize_text(result_text)
        ).ratio()

    result_text, preserved_raw_edges, fell_back_to_raw = _preserve_raw_selection_edges(
        raw_text=raw_text,
        result_text=result_text,
        text_match_score=best_text_score,
    )
    if raw_text.strip():
        best_text_score = SequenceMatcher(
            None, _normalize_text(raw_text), _normalize_text(result_text)
        ).ratio()
    if fell_back_to_raw:
        best_text_score = 0.0

    source_start = min(source_starts, default=None)
    source_end = max(source_ends, default=None)
    if fell_back_to_raw:
        source_start = None
        source_end = None
        matched_sentence_indices = []
        all_page_indices = set()
        all_blocks_by_page = {}
        all_line_regions = []

    matched_blocks_by_page_list = [
        {"page_index": pi, "block_indices": sorted(set(bis))}
        for pi, bis in sorted(all_blocks_by_page.items())
    ]

    if mapped_line_count and raw_line_count:
        resolution_method = "selection_alignment_mixed"
    elif mapped_line_count:
        resolution_method = "selection_alignment"
    else:
        resolution_method = "raw_pdf_text"
    if preserved_raw_edges and resolution_method == "selection_alignment":
        resolution_method = "selection_alignment_mixed"
    if fell_back_to_raw:
        resolution_method = "raw_pdf_text"

    return {
        "text": result_text,
        "raw_pdf_text": raw_text,
        "sentence_indices": matched_sentence_indices,
        "source_offsets": {"start": source_start, "end": source_end},
        "matched_page_indices": sorted(all_page_indices),
        "line_regions": all_line_regions,
        "matched_blocks_by_page": matched_blocks_by_page_list,
        "text_match_score": round(best_text_score, 4),
        "resolution_method": resolution_method,
    }


# ---------------------------------------------------------------------------
# Selection resolution service
# ---------------------------------------------------------------------------


class SelectionResolutionService:
    async def resolve_with_alignment(
        self,
        *,
        document: Document,
        pages: list[SelectionPageRequest],
        raw_text: str,
        session: AsyncSession,
    ) -> dict[str, Any]:
        """Resolve selection geometry using cached ``selection_alignment_json``."""
        artifact = document.artifact
        if artifact is None or artifact.ocr_markdown is None or artifact.ocr_blocks_json is None:
            return self._raw_fallback(document.id, raw_text)

        alignment = artifact.selection_alignment_json

        # Lazy rebuild if absent or stale or older version.
        if not selection_alignment_is_current(
            alignment,
            markdown_text=artifact.ocr_markdown,
            ocr_blocks=artifact.ocr_blocks_json,
            source_pdf=artifact.source_pdf,
        ) or alignment.get("version") != SELECTION_ALIGNMENT_VERSION:
            try:
                alignment = await asyncio.to_thread(
                    build_selection_alignment_index,
                    document_id=str(document.id),
                    markdown_text=artifact.ocr_markdown,
                    ocr_blocks=artifact.ocr_blocks_json,
                    source_pdf=artifact.source_pdf,
                )
                # Persist the rebuilt index.
                repo = DocumentsRepository(session)
                await repo.store_selection_alignment(
                    document_id=document.id,
                    selection_alignment_json=alignment,
                )
                await session.commit()
            except Exception:
                logger.warning(
                    "Failed to rebuild selection alignment for document %s",
                    document.id,
                    exc_info=True,
                )
                alignment = None

        if alignment is not None:
            result = _resolve_from_alignment_index(
                alignment=alignment,
                pages=pages,
                raw_text=raw_text,
                markdown_text=artifact.ocr_markdown,
            )
            if result is not None:
                result["document_id"] = document.id
                return result

        return self._raw_fallback(document.id, raw_text)

    def _raw_fallback(self, document_id: UUID, raw_text: str) -> dict[str, Any]:
        return {
            "document_id": document_id,
            "text": raw_text,
            "raw_pdf_text": raw_text,
            "sentence_indices": [],
            "source_offsets": {"start": None, "end": None},
            "matched_page_indices": [],
            "line_regions": [],
            "matched_blocks_by_page": [],
            "text_match_score": 0.0,
            "resolution_method": "raw_pdf_text",
        }
