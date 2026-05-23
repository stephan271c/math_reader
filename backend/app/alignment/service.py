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
    SelectionAlignmentPageShard,
    _build_source_hashes,
    build_selection_alignment_index,
    iter_selection_alignment_page_shards,
    page_shards_from_selection_alignment_index,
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

    async def build_page_shards(
        self,
        *,
        document_id: object,
        markdown_text: str,
        ocr_blocks: dict[str, Any] | list[Any],
        source_pdf: bytes | None,
    ) -> list[SelectionAlignmentPageShard]:
        if (
            build_selection_alignment_index.__module__
            != "doc_processing.selection.alignment"
        ):
            alignment = await self.build_index(
                document_id=document_id,
                markdown_text=markdown_text,
                ocr_blocks=ocr_blocks,
                source_pdf=source_pdf,
            )
            return page_shards_from_selection_alignment_index(
                document_id=str(document_id),
                markdown_text=markdown_text,
                alignment=alignment,
            )

        shards = await asyncio.to_thread(
            lambda: list(
                iter_selection_alignment_page_shards(
                    document_id=str(document_id),
                    markdown_text=markdown_text,
                    ocr_blocks=ocr_blocks,
                    source_pdf=source_pdf,
                )
            )
        )
        if not shards:
            alignment = await self.build_index(
                document_id=document_id,
                markdown_text=markdown_text,
                ocr_blocks=ocr_blocks,
                source_pdf=source_pdf,
            )
            return page_shards_from_selection_alignment_index(
                document_id=str(document_id),
                markdown_text=markdown_text,
                alignment=alignment,
            )
        return strip_nul_chars(shards)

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

        repository = DocumentsRepository(session)
        current_hashes = _build_source_hashes(
            artifact.ocr_markdown,
            artifact.ocr_blocks_json,
            artifact.source_pdf,
        )
        stored_pages = await repository.list_alignment_pages(document_id=document.id)
        if self._pages_are_current(stored_pages, current_hashes):
            return self._full_index_from_page_json(
                source_hashes=current_hashes,
                page_json=[page.alignment_json for page in stored_pages],
            )

        try:
            shards = await self.build_page_shards(
                document_id=document.id,
                markdown_text=artifact.ocr_markdown,
                ocr_blocks=artifact.ocr_blocks_json,
                source_pdf=artifact.source_pdf,
            )
            await repository.replace_alignment_pages(
                document_id=document.id,
                shards=shards,
            )
            if commit_on_rebuild:
                await session.commit()
            return self._full_index_from_page_json(
                source_hashes=current_hashes,
                page_json=[shard.alignment_json for shard in shards],
            )
        except Exception:
            logger.warning(
                "Failed to rebuild selection alignment for document %s",
                document.id,
                exc_info=True,
            )
            return None

    async def get_current_page_shards(
        self,
        *,
        document: Document,
        page_indices: set[int],
        session: AsyncSession,
        commit_on_rebuild: bool = True,
    ) -> list[dict[str, Any]]:
        artifact = document.artifact
        if (
            artifact is None
            or artifact.ocr_markdown is None
            or artifact.ocr_blocks_json is None
        ):
            return []
        if not page_indices:
            return []

        repository = DocumentsRepository(session)
        current_hashes = _build_source_hashes(
            artifact.ocr_markdown,
            artifact.ocr_blocks_json,
            artifact.source_pdf,
        )
        stored_pages = await repository.list_alignment_pages(
            document_id=document.id,
            page_indices=sorted(page_indices),
        )
        if len(stored_pages) == len(page_indices) and self._pages_are_current(
            stored_pages, current_hashes
        ):
            return [page.alignment_json for page in stored_pages]

        legacy_alignment = artifact.selection_alignment_json
        if (
            selection_alignment_is_current(
                legacy_alignment,
                markdown_text=artifact.ocr_markdown,
                ocr_blocks=artifact.ocr_blocks_json,
                source_pdf=artifact.source_pdf,
            )
            and legacy_alignment.get("version") == SELECTION_ALIGNMENT_VERSION
        ):
            shards = page_shards_from_selection_alignment_index(
                document_id=str(document.id),
                markdown_text=artifact.ocr_markdown,
                alignment=legacy_alignment,
            )
            await repository.replace_alignment_pages(
                document_id=document.id,
                shards=shards,
            )
            if commit_on_rebuild:
                await session.commit()
            return [
                shard.alignment_json
                for shard in shards
                if shard.page_index in page_indices
            ]

        try:
            shards = await self.build_page_shards(
                document_id=document.id,
                markdown_text=artifact.ocr_markdown,
                ocr_blocks=artifact.ocr_blocks_json,
                source_pdf=artifact.source_pdf,
            )
            await repository.replace_alignment_pages(
                document_id=document.id,
                shards=shards,
            )
            if commit_on_rebuild:
                await session.commit()
            return [
                shard.alignment_json
                for shard in shards
                if shard.page_index in page_indices
            ]
        except Exception:
            logger.warning(
                "Failed to rebuild selection alignment pages for document %s",
                document.id,
                exc_info=True,
            )
            return []

    async def get_current_page_summary(
        self,
        *,
        document: Document,
        page_index: int,
        session: AsyncSession,
    ) -> dict[str, Any] | None:
        artifact = document.artifact
        if (
            artifact is None
            or artifact.ocr_markdown is None
            or artifact.ocr_blocks_json is None
        ):
            return None

        page = await DocumentsRepository(session).get_alignment_page(
            document_id=document.id,
            page_index=page_index,
        )
        if page is None:
            return None

        current_hashes = _build_source_hashes(
            artifact.ocr_markdown,
            artifact.ocr_blocks_json,
            artifact.source_pdf,
        )
        if not self._pages_are_current([page], current_hashes):
            return None
        if page.markdown_start_line is None or page.markdown_end_line is None:
            return None
        return {
            "page_index": page.page_index,
            "markdown_start_offset": page.markdown_start_offset,
            "markdown_end_offset": page.markdown_end_offset,
            "markdown_start_line": page.markdown_start_line,
            "markdown_end_line": page.markdown_end_line,
            "confidence": page.confidence or "medium",
        }

    def _pages_are_current(
        self,
        pages: list[Any],
        source_hashes: dict[str, str | None],
    ) -> bool:
        if not pages:
            return False
        return all(
            page.alignment_version == SELECTION_ALIGNMENT_VERSION
            and page.source_ocr_markdown_sha256 == source_hashes["ocr_markdown_sha256"]
            and page.source_ocr_blocks_sha256 == source_hashes["ocr_blocks_sha256"]
            and page.source_pdf_sha256 == source_hashes["source_pdf_sha256"]
            for page in pages
        )

    def _full_index_from_page_json(
        self,
        *,
        source_hashes: dict[str, str | None],
        page_json: list[dict[str, Any]],
    ) -> dict[str, Any]:
        lines = [
            line
            for page in sorted(page_json, key=lambda item: item.get("page_index", -1))
            for line in page.get("lines", [])
            if isinstance(line, dict)
        ]
        return {
            "version": SELECTION_ALIGNMENT_VERSION,
            "source_hashes": source_hashes,
            "lines": lines,
            "build_summary": {
                "line_count": len(lines),
                "mapped_line_count": sum(
                    1 for line in lines if line.get("markdown_fragments")
                ),
            },
        }
