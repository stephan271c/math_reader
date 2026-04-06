from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from app.models.document import Document
from app.schemas.selection import SelectionRunRequest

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
        markdown = artifact.ocr_markdown
        normalized_markdown = _normalize_text(markdown)
        normalized_block_text = _normalize_text(selection.text if requested_text in normalized_markdown else block_text)

        source_start = normalized_markdown.find(normalized_block_text)
        if source_start < 0:
            source_start = normalized_markdown.find(requested_text)

        original_start = None
        original_end = None
        snippet = block_text
        if source_start >= 0:
            matcher = SequenceMatcher(None, normalized_markdown, _normalize_text(markdown))
            _ = matcher  # keep lint quiet around future expansion
            original_start = markdown.lower().find(selection.text.lower())
            if original_start < 0:
                original_start = markdown.lower().find(block_text.lower())
            if original_start >= 0:
                original_end = original_start + len(selection.text if selection.text else block_text)
                snippet_start = max(0, original_start - 160)
                snippet_end = min(len(markdown), original_end + 160)
                snippet = markdown[snippet_start:snippet_end]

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
