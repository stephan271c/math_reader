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

    Returns a result dict on success, or None to fall back to the legacy path.
    """
    sentences_list = alignment.get("sentences")
    line_to_sentence = alignment.get("line_to_sentence_indices", {})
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

    # Iterate all sentence line regions on the selected pages.
    selected_pages = set(page_rects.keys())
    matched_global_lines: set[int] = set()

    for sentence in sentences_list:
        for lr in sentence.get("line_regions", []):
            if not isinstance(lr, dict):
                continue
            page_idx = lr.get("page_index")
            if page_idx not in selected_pages:
                continue
            bbox = lr.get("bbox_2d")
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            gli = lr.get("global_line_index")
            if not isinstance(gli, int):
                continue
            for sel_rect in page_rects[page_idx]:
                if _center_inside_rect(bbox, sel_rect) or _line_overlap_ratio(bbox, sel_rect) > _LINE_OVERLAP_THRESHOLD:
                    matched_global_lines.add(gli)
                    break

    if not matched_global_lines:
        return None

    # Expand matched lines through line_to_sentence_indices.
    candidate_sentence_indices: set[int] = set()
    for gli in matched_global_lines:
        key = str(gli)
        sentence_ids = line_to_sentence.get(key, [])
        if isinstance(sentence_ids, list):
            candidate_sentence_indices.update(sentence_ids)

    if not candidate_sentence_indices:
        return None

    # Same-line multi-sentence disambiguation.
    # If multiple sentences share matched lines, use raw text as a hint.
    if len(candidate_sentence_indices) > 1 and raw_text.strip():
        normalized_raw = _normalize_text(raw_text)
        scored: list[tuple[float, int]] = []
        for si in candidate_sentence_indices:
            if si < 0 or si >= len(sentences_list):
                continue
            s_text = sentences_list[si].get("markdown_text", "")
            score = SequenceMatcher(None, normalized_raw, _normalize_text(s_text)).ratio()
            scored.append((score, si))

        # If some sentences clearly match better, keep only those.
        if scored:
            scored.sort(key=lambda t: -t[0])
            best_score = scored[0][0]
            # Only narrow if there's a clear separation.
            if best_score > 0.3:
                threshold = max(0.25, best_score * 0.5)
                narrowed = {si for sc, si in scored if sc >= threshold}
                # Only narrow if it actually reduces; otherwise keep all.
                if narrowed and len(narrowed) < len(candidate_sentence_indices):
                    candidate_sentence_indices = narrowed

    # Sort by markdown offset order.
    sorted_indices = sorted(
        (si for si in candidate_sentence_indices if 0 <= si < len(sentences_list)),
        key=lambda si: sentences_list[si].get("markdown_offsets", {}).get("start", 0),
    )

    if not sorted_indices:
        return None

    # Build result text and metadata.
    result_parts: list[str] = []
    all_line_regions: list[dict[str, Any]] = []
    all_page_indices: set[int] = set()
    all_blocks_by_page: dict[int, list[int]] = {}
    best_text_score = 0.0

    for si in sorted_indices:
        sentence = sentences_list[si]
        result_parts.append(sentence.get("markdown_text", ""))
        for lr in sentence.get("line_regions", []):
            if isinstance(lr, dict):
                all_line_regions.append(lr)
        for pi in sentence.get("page_indices", []):
            all_page_indices.add(pi)
        for br in sentence.get("block_regions", []):
            if isinstance(br, dict):
                pi = br.get("page_index")
                bi = br.get("block_index")
                if isinstance(pi, int) and isinstance(bi, int):
                    all_blocks_by_page.setdefault(pi, []).append(bi)

    result_text = "\n\n".join(result_parts)

    # Score the result against raw text.
    if raw_text.strip():
        best_text_score = SequenceMatcher(
            None, _normalize_text(raw_text), _normalize_text(result_text)
        ).ratio()

    offsets = [sentences_list[si].get("markdown_offsets", {}) for si in sorted_indices]
    source_start = min((o.get("start") for o in offsets if isinstance(o.get("start"), int)), default=None)
    source_end = max((o.get("end") for o in offsets if isinstance(o.get("end"), int)), default=None)

    matched_blocks_by_page = [
        {"page_index": pi, "block_indices": sorted(set(bis))}
        for pi, bis in sorted(all_blocks_by_page.items())
    ]

    return {
        "text": result_text,
        "raw_pdf_text": raw_text,
        "sentence_indices": sorted_indices,
        "source_offsets": {"start": source_start, "end": source_end},
        "matched_page_indices": sorted(all_page_indices),
        "line_regions": all_line_regions,
        "matched_blocks_by_page": matched_blocks_by_page,
        "text_match_score": round(best_text_score, 4),
        "resolution_method": "selection_alignment",
    }


# ---------------------------------------------------------------------------
# Legacy OCR-block fallback
# ---------------------------------------------------------------------------


def _resolve_from_line_matches(*, document: Document, selection: SelectionRunRequest) -> tuple[int | None, int | None, str | None]:
    artifact = document.artifact
    if artifact is None or artifact.ocr_markdown is None or artifact.ocr_blocks_json is None:
        return None, None, None

    layout_context = build_document_layout_context(
        document_id=str(document.id),
        markdown_text=artifact.ocr_markdown,
        ocr_blocks=artifact.ocr_blocks_json,
        source_pdf=artifact.source_pdf,
    )
    resolver = layout_context.region_resolver
    bbox_regions = _selection_bbox_regions(selection)
    if not bbox_regions or not resolver.pdf_line_index:
        return None, None, None

    matched_line_regions = resolver.line_regions_for_span(
        None,
        None,
        fallback_text=selection.text,
        bbox_regions=bbox_regions,
        topk=1,
    )
    matched_line_indices = {
        int(region["global_line_index"])
        for region in matched_line_regions
        if isinstance(region, dict) and isinstance(region.get("global_line_index"), int)
    }
    if not matched_line_indices:
        return None, None, None

    matched_fragments = [
        fragment
        for fragment in resolver.document_fragment_spans
        if any(
            isinstance(line_region, dict) and line_region.get("global_line_index") in matched_line_indices
            for line_region in fragment.line_regions
        )
    ]
    if not matched_fragments:
        return None, None, None

    source_start = min(fragment.start for fragment in matched_fragments)
    source_end = max(fragment.end for fragment in matched_fragments)
    if source_start >= source_end:
        return None, None, None

    snippet_start = max(0, source_start - 160)
    snippet_end = min(len(artifact.ocr_markdown), source_end + 160)
    return source_start, source_end, artifact.ocr_markdown[snippet_start:snippet_end]


class SelectionResolutionService:
    def resolve(self, *, document: Document, selection: SelectionRunRequest) -> dict[str, Any]:
        artifact = document.artifact
        if artifact is None or artifact.ocr_blocks_json is None or artifact.ocr_markdown is None:
            raise ValueError("Document does not have OCR artifacts available.")

        pages = artifact.ocr_blocks_json.get("pages") if isinstance(artifact.ocr_blocks_json, dict) else artifact.ocr_blocks_json
        if not isinstance(pages, list):
            raise ValueError("Unexpected OCR blocks schema for selected selection.")

        requested_text = _normalize_text(selection.text)
        scored_candidates: list[tuple[float, int, int, dict[str, Any]]] = []
        best_blocks_by_page: dict[int, tuple[float, int, dict[str, Any]]] = {}

        for selection_page in selection.pages:
            if selection_page.page_index >= len(pages):
                raise ValueError("Requested page is outside the OCR artifact bounds.")

            page = pages[selection_page.page_index]
            if not isinstance(page, list):
                raise ValueError("Unexpected OCR blocks schema for selected page.")

            rects = [(rect.x0, rect.y0, rect.x1, rect.y1) for rect in selection_page.rects]
            for idx, block in enumerate(page):
                if not isinstance(block, dict):
                    continue
                block_text = str(block.get("content") or "")
                if not block_text.strip():
                    continue
                bbox = block.get("bbox_2d")
                overlap_score = 0.0
                if isinstance(bbox, list) and len(bbox) == 4:
                    block_rect = tuple(float(item) for item in bbox)
                    overlap_score = max(
                        (_rect_overlap(block_rect, rect) for rect in rects),
                        default=0.0,
                    )
                text_score = SequenceMatcher(None, requested_text, _normalize_text(block_text)).ratio()
                total_score = text_score + overlap_score
                scored_candidates.append((total_score, selection_page.page_index, idx, block))

                best_on_page = best_blocks_by_page.get(selection_page.page_index)
                if best_on_page is None or total_score > best_on_page[0]:
                    best_blocks_by_page[selection_page.page_index] = (total_score, idx, block)

        if not scored_candidates:
            raise ValueError("No OCR blocks were available on the requested pages.")

        scored_candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best_page_index, best_idx, best_block = scored_candidates[0]

        block_text = str(best_block.get("content") or selection.text)
        original_start, original_end, snippet = _resolve_from_line_matches(
            document=document,
            selection=selection,
        )
        if snippet is None:
            snippet = block_text

        matched_pages = sorted(best_blocks_by_page)
        matched_blocks_by_page = [
            {
                "page_index": page_index,
                "block_indices": [int(block.get("index", idx))],
            }
            for page_index, (_, idx, block) in sorted(best_blocks_by_page.items())
        ]

        return {
            "document_id": document.id,
            "matched_page_index": best_page_index,
            "matched_page_indices": matched_pages,
            "matched_block_indices": [int(best_block.get("index", best_idx))],
            "matched_blocks_by_page": matched_blocks_by_page,
            "snippet": snippet,
            "source_offsets": {"start": original_start, "end": original_end},
            "text_match_score": round(best_score, 4),
        }

    async def resolve_with_alignment(
        self,
        *,
        document: Document,
        pages: list[SelectionPageRequest],
        raw_text: str,
        session: AsyncSession,
    ) -> dict[str, Any]:
        """Primary resolve path using cached ``selection_alignment_json``.

        Falls back to the legacy OCR-block path if alignment is unavailable or
        produces no matches.
        """
        artifact = document.artifact
        if artifact is None or artifact.ocr_markdown is None or artifact.ocr_blocks_json is None:
            raise ValueError("Document does not have OCR artifacts available.")

        alignment = artifact.selection_alignment_json

        # Lazy rebuild if absent or stale.
        if not selection_alignment_is_current(
            alignment,
            markdown_text=artifact.ocr_markdown,
            ocr_blocks=artifact.ocr_blocks_json,
            source_pdf=artifact.source_pdf,
        ):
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

        # Try the cached alignment path.
        if alignment is not None:
            result = _resolve_from_alignment_index(
                alignment=alignment,
                pages=pages,
                raw_text=raw_text,
            )
            if result is not None:
                result["document_id"] = document.id
                return result

        # Fallback: use the legacy OCR-block resolve.
        selection_run = SelectionRunRequest(
            document_id=document.id,
            pages=pages,
            text=raw_text,
        )
        legacy_result = self.resolve(document=document, selection=selection_run)

        # Reformat the legacy result into the resolve response shape.
        return {
            "document_id": document.id,
            "text": legacy_result.get("snippet", raw_text),
            "raw_pdf_text": raw_text,
            "sentence_indices": [],
            "source_offsets": legacy_result.get("source_offsets", {"start": None, "end": None}),
            "matched_page_indices": legacy_result.get("matched_page_indices", []),
            "line_regions": [],
            "matched_blocks_by_page": legacy_result.get("matched_blocks_by_page", []),
            "text_match_score": legacy_result.get("text_match_score", 0.0),
            "resolution_method": "ocr_block_fallback",
        }
