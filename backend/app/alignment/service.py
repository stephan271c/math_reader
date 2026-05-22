from __future__ import annotations

import asyncio
import logging
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.models import Document
from app.documents.repository import DocumentsRepository
from app.utils.sanitization import strip_nul_chars
from doc_processing.selection.alignment import (
    SELECTION_ALIGNMENT_VERSION,
    build_selection_alignment_index,
    selection_alignment_is_current,
)

logger = logging.getLogger(__name__)


class AlignmentIndexService:
    async def build_index(
        self,
        *,
        document_id: object,
        markdown_text: str,
        ocr_blocks: dict[str, Any] | list[Any],
        source_pdf: bytes | None,
    ) -> dict[str, Any]:
        alignment = await asyncio.to_thread(
            build_selection_alignment_index,
            document_id=str(document_id),
            markdown_text=markdown_text,
            ocr_blocks=ocr_blocks,
            source_pdf=source_pdf,
        )
        return strip_nul_chars(alignment)

    async def get_current_index(
        self,
        *,
        document: Document,
        session: AsyncSession,
        commit_on_rebuild: bool = True,
    ) -> dict[str, Any] | None:
        artifact = document.artifact
        if (
            artifact is None
            or artifact.ocr_markdown is None
            or artifact.ocr_blocks_json is None
        ):
            return None

        alignment = artifact.selection_alignment_json
        if (
            selection_alignment_is_current(
                alignment,
                markdown_text=artifact.ocr_markdown,
                ocr_blocks=artifact.ocr_blocks_json,
                source_pdf=artifact.source_pdf,
            )
            and alignment.get("version") == SELECTION_ALIGNMENT_VERSION
        ):
            return alignment

        try:
            alignment = await self.build_index(
                document_id=document.id,
                markdown_text=artifact.ocr_markdown,
                ocr_blocks=artifact.ocr_blocks_json,
                source_pdf=artifact.source_pdf,
            )
            await DocumentsRepository(session).store_selection_alignment(
                document_id=document.id,
                selection_alignment_json=alignment,
            )
            if commit_on_rebuild:
                await session.commit()
            return alignment
        except Exception:
            logger.warning(
                "Failed to rebuild selection alignment for document %s",
                document.id,
                exc_info=True,
            )
            return None
