"""Load immutable OCR source snapshots from stored document artifacts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import cast
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.repositories.artifacts import require_ocr_source_artifact
from app.documents.repositories.documents import DocumentsRepository
from doc_processing.layout.bbox_index import OcrBlocksPayload
from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    build_pdf_backed_document_layout_context,
)


@dataclass(frozen=True, slots=True, init=False)
class DocumentOcrSource:
    """OCR artifact snapshot used after the database session boundary.

    Nested OCR block geometry is defensively copied so downstream layout code
    cannot mutate the persisted-source view by accident.
    """

    document_id: UUID
    source_pdf: bytes
    ocr_markdown: str
    _ocr_blocks: OcrBlocksPayload = field(repr=False)
    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None
    source_pdf_sha256: str | None

    def __init__(
        self,
        *,
        document_id: UUID,
        source_pdf: bytes,
        ocr_markdown: str,
        ocr_blocks: OcrBlocksPayload,
        ocr_markdown_sha256: str | None,
        ocr_blocks_sha256: str | None,
        source_pdf_sha256: str | None,
    ) -> None:
        object.__setattr__(self, "document_id", document_id)
        object.__setattr__(self, "source_pdf", source_pdf)
        object.__setattr__(self, "ocr_markdown", ocr_markdown)
        object.__setattr__(self, "_ocr_blocks", deepcopy(ocr_blocks))
        object.__setattr__(self, "ocr_markdown_sha256", ocr_markdown_sha256)
        object.__setattr__(self, "ocr_blocks_sha256", ocr_blocks_sha256)
        object.__setattr__(self, "source_pdf_sha256", source_pdf_sha256)

    @property
    def ocr_blocks(self) -> OcrBlocksPayload:
        """Return a fresh OCR block payload copy for each caller."""

        return deepcopy(self._ocr_blocks)

    @property
    def page_count(self) -> int:
        return len(self._ocr_blocks)

    @property
    def block_count(self) -> int:
        return sum(len(page) for page in self._ocr_blocks)

    @property
    def source_pdf_byte_count(self) -> int:
        return len(self.source_pdf)


@dataclass(frozen=True, slots=True)
class PdfBackedOcrLayoutSource:
    """OCR source paired with PDF-derived line geometry for layout-aware stages."""

    ocr_source: DocumentOcrSource
    layout_context: PdfBackedDocumentLayoutContext

    @property
    def ocr_markdown(self) -> str:
        return self.ocr_source.ocr_markdown

    @property
    def page_count(self) -> int:
        return self.ocr_source.page_count

    @property
    def block_count(self) -> int:
        return self.ocr_source.block_count

    @property
    def source_pdf_byte_count(self) -> int:
        return self.ocr_source.source_pdf_byte_count


async def load_document_ocr_source(
    session: AsyncSession,
    *,
    document_id: UUID,
) -> DocumentOcrSource:
    """Load the artifact pieces required by OCR-backed downstream pipelines."""

    document = await DocumentsRepository(session).get_for_ocr_source_load(document_id)
    if document is None:
        raise DocumentPipelineDocumentMissing(f"Document {document_id} was not found.")

    artifact = require_ocr_source_artifact(
        document.artifact,
        document_id=document_id,
    )
    source_pdf = artifact.source_pdf
    assert isinstance(source_pdf, bytes)
    ocr_markdown = artifact.ocr_markdown
    assert isinstance(ocr_markdown, str)
    ocr_blocks_json = artifact.ocr_blocks_json
    assert ocr_blocks_json is not None

    return DocumentOcrSource(
        document_id=document_id,
        source_pdf=source_pdf,
        ocr_markdown=ocr_markdown,
        ocr_blocks=cast(OcrBlocksPayload, ocr_blocks_json),
        ocr_markdown_sha256=artifact.ocr_markdown_sha256,
        ocr_blocks_sha256=artifact.ocr_blocks_sha256,
        source_pdf_sha256=artifact.source_pdf_sha256,
    )


def build_pdf_backed_ocr_layout_source(
    ocr_source: DocumentOcrSource,
) -> PdfBackedOcrLayoutSource:
    """Attach PDF line geometry to a stored OCR source snapshot."""

    return PdfBackedOcrLayoutSource(
        ocr_source=ocr_source,
        layout_context=build_pdf_backed_document_layout_context(
            document_id=str(ocr_source.document_id),
            markdown_text=ocr_source.ocr_markdown,
            ocr_blocks=ocr_source.ocr_blocks,
            source_pdf=ocr_source.source_pdf,
        ),
    )


async def load_pdf_backed_ocr_layout_source(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    document_id: UUID,
) -> PdfBackedOcrLayoutSource:
    """Load OCR artifacts, then build layout context outside the DB session."""

    async with session_factory() as session:
        ocr_source = await load_document_ocr_source(
            session,
            document_id=document_id,
        )

    return build_pdf_backed_ocr_layout_source(ocr_source)
