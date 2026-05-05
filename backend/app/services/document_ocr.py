from __future__ import annotations

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import UUID

from glmocr import GlmOcr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.models.enums import DocumentStatus
from app.repositories.documents import DocumentsRepository
from app.services.ocr_runtime import OcrRuntimeManager
from doc_processing.document_pipeline.selection_alignment import (
    build_selection_alignment_index,
)

import logging

logger = logging.getLogger(__name__)


def _strip_postgres_nul_chars(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [_strip_postgres_nul_chars(item) for item in value]
    if isinstance(value, dict):
        return {
            _strip_postgres_nul_chars(key): _strip_postgres_nul_chars(item)
            for key, item in value.items()
        }
    return value


class DocumentOcrService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings | None = None,
        runtime_manager: OcrRuntimeManager | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings or get_settings()
        self.runtime_manager = runtime_manager or OcrRuntimeManager(self.settings)

    async def process_document(self, document_id: UUID) -> None:
        try:
            source_pdf = await self._load_source_pdf(document_id)
            await self.runtime_manager.ensure_runtime_async()
            markdown, blocks = await asyncio.to_thread(self._run_ocr_with_tempfile, source_pdf)
            await self._store_success(document_id, markdown, blocks, source_pdf)
        except Exception:
            await self._mark_failed(document_id)
            raise

    async def _load_source_pdf(self, document_id: UUID) -> bytes:
        async with self.session_factory() as session:
            repository = DocumentsRepository(session)
            document = await repository.get(document_id)
            if document is None:
                raise ValueError(f"Document {document_id} was not found.")
            if document.artifact is None or document.artifact.source_pdf is None:
                raise ValueError(f"Document {document_id} does not have source PDF bytes.")
            return document.artifact.source_pdf

    def _run_ocr_with_tempfile(self, source_pdf: bytes) -> tuple[str, dict | list]:
        with TemporaryDirectory(prefix="math-reader-ocr-") as temp_dir:
            input_pdf_path = Path(temp_dir) / "source.pdf"
            input_pdf_path.write_bytes(source_pdf)
            return self._run_ocr(input_pdf_path)

    def _run_ocr(self, input_pdf_path: Path) -> tuple[str, dict | list]:
        with GlmOcr(
            mode="selfhosted",
            model="glm-ocr",
            ocr_api_host=self.settings.ocr_api_host,
            ocr_api_port=self.settings.ocr_api_port,
            layout_device=self.settings.ocr_layout_device,
            enable_layout=self.settings.ocr_enable_layout,
        ) as parser:
            result = parser.parse(str(input_pdf_path), save_layout_visualization=False)

        markdown = result.markdown_result or ""
        markdown = _strip_postgres_nul_chars(markdown)
        if not markdown.strip():
            raise ValueError("OCR markdown output was empty.")

        blocks = _strip_postgres_nul_chars(result.json_result)
        if not isinstance(blocks, (dict, list)):
            raise ValueError("OCR JSON result must be a dict or list.")

        return markdown, blocks

    async def _store_success(
        self,
        document_id: UUID,
        markdown: str,
        blocks: dict | list,
        source_pdf: bytes,
    ) -> None:
        # Build selection alignment index defensively.
        alignment: dict | None = None
        try:
            alignment = await asyncio.to_thread(
                build_selection_alignment_index,
                document_id=str(document_id),
                markdown_text=markdown,
                ocr_blocks=blocks,
                source_pdf=source_pdf,
            )
            alignment = _strip_postgres_nul_chars(alignment)
        except Exception:
            logger.warning(
                "Failed to build selection alignment for document %s; storing OCR without alignment.",
                document_id,
                exc_info=True,
            )

        async with self.session_factory() as session:
            repository = DocumentsRepository(session)
            await repository.store_ocr_result(
                document_id=document_id,
                ocr_markdown=_strip_postgres_nul_chars(markdown),
                ocr_blocks_json=_strip_postgres_nul_chars(blocks),
                status=DocumentStatus.ocr_ready,
                selection_alignment_json=alignment,
            )
            await session.commit()

    async def _mark_failed(self, document_id: UUID) -> None:
        async with self.session_factory() as session:
            repository = DocumentsRepository(session)
            try:
                await repository.update_status(document_id, DocumentStatus.failed)
            except ValueError:
                return
            await session.commit()
