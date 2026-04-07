from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import UUID

from glmocr import GlmOcr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.models.enums import DocumentStatus
from app.repositories.documents import DocumentsRepository
from app.services.ocr_runtime import OcrRuntimeManager
from doc_processing.document_pipeline.paths import DocumentWorkspace
from project_paths import ARTIFACTS_ROOT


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
            workspace = await asyncio.to_thread(self._prepare_workspace, document_id, source_pdf)
            await self.runtime_manager.ensure_runtime_async()
            markdown, blocks = await asyncio.to_thread(self._run_ocr, workspace.input_pdf_path)
            await asyncio.to_thread(self._write_ocr_outputs, workspace, markdown, blocks)
            await self._store_success(document_id, markdown, blocks)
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

    def _prepare_workspace(self, document_id: UUID, source_pdf: bytes) -> DocumentWorkspace:
        workspace = DocumentWorkspace(
            root=(ARTIFACTS_ROOT / str(document_id)).resolve(),
            document_id=str(document_id),
        )
        workspace.ensure_dirs()
        workspace.input_pdf_path.write_bytes(source_pdf)
        return workspace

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
        if not markdown.strip():
            raise ValueError("OCR markdown output was empty.")

        blocks = result.json_result
        if not isinstance(blocks, (dict, list)):
            raise ValueError("OCR JSON result must be a dict or list.")

        return markdown, blocks

    def _write_ocr_outputs(self, workspace: DocumentWorkspace, markdown: str, blocks: dict | list) -> None:
        workspace.ocr_markdown_path.write_text(markdown, encoding="utf-8")
        workspace.ocr_blocks_path.write_text(
            json.dumps(blocks, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    async def _store_success(self, document_id: UUID, markdown: str, blocks: dict | list) -> None:
        async with self.session_factory() as session:
            repository = DocumentsRepository(session)
            await repository.store_ocr_result(
                document_id=document_id,
                ocr_markdown=markdown,
                ocr_blocks_json=blocks,
                status=DocumentStatus.ocr_ready,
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
