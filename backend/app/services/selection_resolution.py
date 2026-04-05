from __future__ import annotations

import math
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
        if not isinstance(pages, list) or selection.page_index >= len(pages):
            raise ValueError("Requested page is outside the OCR artifact bounds.")

        page = pages[selection.page_index]
        if not isinstance(page, list):
            raise ValueError("Unexpected OCR blocks schema for selected page.")

        requested_text = _normalize_text(selection.text)
        rects = [(rect.x0, rect.y0, rect.x1, rect.y1) for rect in selection.rects]
        scored_candidates: list[tuple[float, int, dict[str, Any]]] = []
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
                overlap_score = max((_rect_overlap(block_rect, rect) for rect in rects), default=0.0)
            text_score = SequenceMatcher(None, requested_text, _normalize_text(block_text)).ratio()
            scored_candidates.append((text_score + overlap_score, idx, block))

        if not scored_candidates:
            raise ValueError("No OCR blocks were available on the requested page.")

        scored_candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best_idx, best_block = scored_candidates[0]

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

        return {
            "document_id": document.id,
            "matched_page_index": selection.page_index,
            "matched_block_indices": [int(best_block.get("index", best_idx))],
            "snippet": snippet,
            "source_offsets": {"start": original_start, "end": original_end},
            "text_match_score": round(best_score, 4),
        }
