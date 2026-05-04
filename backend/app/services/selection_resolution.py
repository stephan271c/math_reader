from __future__ import annotations

import asyncio
import logging
import re
from difflib import SequenceMatcher
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
from app.repositories.documents import DocumentsRepository
from app.schemas.selection import SelectionPageRequest, SelectionRunRequest
from doc_processing.document_pipeline.document_layout import build_document_layout_context
from doc_processing.document_pipeline.selection_alignment import (
    build_selection_alignment_index,
    selection_alignment_is_current,
)

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_text(value: str) -> str:
    return _WHITESPACE_RE.sub(" ", value).strip().lower()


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


def _selection_bbox_regions(selection: SelectionRunRequest) -> list[dict[str, Any]]:
    return [
        {
            "page_index": selection_page.page_index,
            "bbox_2d": [rect.x0, rect.y0, rect.x1, rect.y1],
        }
        for selection_page in selection.pages
        for rect in selection_page.rects
    ]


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
) -> dict[str, Any] | None:
    """Resolve selection geometry through the cached alignment index.

    Returns a result dict on success, or None to fall back to raw text.
    """
    sentences_list = alignment.get("sentences")
    line_to_sentence = alignment.get("line_to_sentence_indices", {})
    pdf_lines = alignment.get("pdf_lines", [])
    
    if not isinstance(sentences_list, list) or not sentences_list:
        return None

    # Build per-page selection rects.
    page_rects: dict[int, list[tuple[float, float, float, float]]] = {}
    for page in pages:
        rects = []
        for r in page.rects:
            x0, y0 = min(r.x0, r.x1), min(r.y0, r.y1)
            x1, y1 = max(r.x0, r.x1), max(r.y0, r.y1)
            rects.append((x0, y0, x1, y1))
        if rects:
            page_rects[page.page_index] = rects

    if not page_rects:
        return None

    # Select physical lines that fall inside the selection rects
    selected_lines: list[dict[str, Any]] = []
    for line in pdf_lines:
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

    result_parts: list[str] = []
    emitted_sentences: set[int] = set()
    all_line_regions: list[dict[str, Any]] = []
    all_page_indices: set[int] = set()
    all_blocks_by_page: dict[int, list[int]] = {}
    
    # Track the actual sequence of sentences we matched
    matched_sentence_indices: list[int] = []

    for line in selected_lines:
        gli = line.get("global_line_index")
        if not isinstance(gli, int):
            continue
            
        all_page_indices.add(line.get("page_index", 0))
            
        sentence_ids = line_to_sentence.get(str(gli), [])
        if sentence_ids and isinstance(sentence_ids, list):
            # Line is mapped to one or more markdown sentences
            for si in sentence_ids:
                if si not in emitted_sentences:
                    emitted_sentences.add(si)
                    matched_sentence_indices.append(si)
                    sentence = sentences_list[si]
                    result_parts.append(sentence.get("markdown_text", ""))
                    
                    for lr in sentence.get("line_regions", []):
                        if isinstance(lr, dict):
                            all_line_regions.append(lr)
                    for br in sentence.get("block_regions", []):
                        if isinstance(br, dict):
                            pi = br.get("page_index")
                            bi = br.get("block_index")
                            if isinstance(pi, int) and isinstance(bi, int):
                                all_blocks_by_page.setdefault(pi, []).append(bi)
        else:
            # Line is unmapped, append verbatim raw text
            text = line.get("text", "")
            if text.strip():
                result_parts.append(text)

    result_text = " ".join(p.strip() for p in result_parts if p.strip())

    # Score the result against raw text.
    best_text_score = 0.0
    if raw_text.strip():
        best_text_score = SequenceMatcher(
            None, _normalize_text(raw_text), _normalize_text(result_text)
        ).ratio()

    offsets = [sentences_list[si].get("markdown_offsets", {}) for si in matched_sentence_indices]
    source_start = min((o.get("start") for o in offsets if isinstance(o.get("start"), int)), default=None)
    source_end = max((o.get("end") for o in offsets if isinstance(o.get("end"), int)), default=None)

    matched_blocks_by_page_list = [
        {"page_index": pi, "block_indices": sorted(set(bis))}
        for pi, bis in sorted(all_blocks_by_page.items())
    ]

    return {
        "text": result_text,
        "raw_pdf_text": raw_text,
        "sentence_indices": matched_sentence_indices,
        "source_offsets": {"start": source_start, "end": source_end},
        "matched_page_indices": sorted(all_page_indices),
        "line_regions": all_line_regions,
        "matched_blocks_by_page": matched_blocks_by_page_list,
        "text_match_score": round(best_text_score, 4),
        "resolution_method": "selection_alignment",
    }


# ---------------------------------------------------------------------------
# Legacy OCR-block fallback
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
        ) or alignment.get("version") != 2:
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
            "resolution_method": "raw_fallback",
        }
