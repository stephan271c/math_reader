from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.alignment.service import AlignmentIndexService
from app.documents.models import Document
from app.selection.schemas import SelectionPageRequest
from doc_processing.selection.resolution import resolve_from_alignment_index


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
        if (
            artifact is None
            or artifact.ocr_markdown is None
            or artifact.ocr_blocks_json is None
        ):
            return self._raw_fallback(document.id, raw_text)

        if session is None:
            alignment = artifact.selection_alignment_json
        else:
            page_indices = {page.page_index for page in pages}
            alignment_pages = await AlignmentIndexService().get_current_page_shards(
                document=document,
                page_indices=page_indices,
                session=session,
            )
            alignment = {
                "lines": [
                    line
                    for page in alignment_pages
                    for line in page.get("lines", [])
                    if isinstance(line, dict)
                ]
            }

        if alignment is not None:
            result = resolve_from_alignment_index(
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
