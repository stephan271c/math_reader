from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from glmocr import GlmOcr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.db.sanitization import strip_nul_chars
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
)
from app.documents.alignment import AlignmentIndexService
from app.documents.repository import DocumentsRepository
from app.ingestion.runtime import OcrRuntimeManager
from doc_processing.layout.bbox_index import (
    OcrBlocksPayload,
    parse_glm_ocr_blocks_payload,
)

logger = logging.getLogger(__name__)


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
            markdown, blocks = await asyncio.to_thread(
                self._run_ocr_with_tempfile, source_pdf
            )
            await self._store_success(document_id, markdown, blocks, source_pdf)
        except DocumentPipelineDocumentMissing:
            return
        except Exception:
            await self._mark_failed(document_id)
            raise

    async def _load_source_pdf(self, document_id: UUID) -> bytes:
        async with self.session_factory() as session:
            repository = DocumentsRepository(session)
            document = await repository.get_for_pdf_read(document_id)
            if document is None:
                raise DocumentPipelineDocumentMissing(
                    f"Document {document_id} was not found."
                )
            if document.artifact is None or document.artifact.source_pdf is None:
                raise ValueError(
                    f"Document {document_id} does not have source PDF bytes."
                )
            return document.artifact.source_pdf

    def _run_ocr_with_tempfile(self, source_pdf: bytes) -> tuple[str, OcrBlocksPayload]:
        with TemporaryDirectory(prefix="math-reader-ocr-") as temp_dir:
            input_pdf_path = Path(temp_dir) / "source.pdf"
            input_pdf_path.write_bytes(source_pdf)
            return self._run_ocr(input_pdf_path)

    def _run_ocr(self, input_pdf_path: Path) -> tuple[str, OcrBlocksPayload]:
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
        markdown = strip_nul_chars(markdown)
        if not markdown.strip():
            raise ValueError("OCR markdown output was empty.")

        raw_blocks = strip_nul_chars(result.json_result)
        blocks = parse_glm_ocr_blocks_payload(raw_blocks)

        return markdown, blocks

    async def _store_success(
        self,
        document_id: UUID,
        markdown: str,
        blocks: OcrBlocksPayload,
        source_pdf: bytes,
    ) -> None:
        async with self.session_factory() as session:
            document = await DocumentPipelineStateService(session).store_ocr_success(
                document_id=document_id,
                ocr_markdown=markdown,
                ocr_blocks_json=blocks,
            )
            try:
                await AlignmentIndexService().rebuild_alignment_pages(
                    document=document,
                    session=session,
                    commit_on_rebuild=False,
                )
            except Exception:
                logger.warning(
                    "Failed to build selection alignment for document %s; storing OCR without alignment.",
                    document_id,
                    exc_info=True,
                )
            await session.commit()

    async def _mark_failed(self, document_id: UUID) -> None:
        async with self.session_factory() as session:
            try:
                await DocumentPipelineStateService(session).mark_ocr_failed(document_id)
            except DocumentPipelineDocumentMissing:
                return
            await session.commit()
