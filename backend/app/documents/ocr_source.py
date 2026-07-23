"""Load immutable OCR source snapshots from stored document artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.repositories.documents import DocumentsRepository
from app.documents.repositories.artifacts import require_pdf_line_index_artifact
from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    build_document_layout_context,
)
from doc_processing.layout.ocr_content import CanonicalOcrContent
from doc_processing.layout.pdf_line_index import PdfLineIndex


@dataclass(frozen=True, slots=True)
class DocumentOcrSource:
    """Hydrated canonical OCR content and its stored source provenance."""

    document_id: UUID
    source_pdf: bytes
    content: CanonicalOcrContent
    pdf_line_index: PdfLineIndex
    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None
    source_pdf_sha256: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, UUID):
            raise TypeError("DocumentOcrSource.document_id must be UUID.")
        if not isinstance(self.source_pdf, bytes) or not self.source_pdf:
            raise ValueError("DocumentOcrSource.source_pdf must be non-empty bytes.")
        if not isinstance(self.content, CanonicalOcrContent):
            raise TypeError("DocumentOcrSource.content must be CanonicalOcrContent.")
        if not isinstance(self.pdf_line_index, PdfLineIndex):
            raise TypeError("DocumentOcrSource.pdf_line_index must be PdfLineIndex.")

    @property
    def source_pdf_byte_count(self) -> int:
        return len(self.source_pdf)


@dataclass(frozen=True, slots=True)
class PdfBackedOcrLayoutSource:
    """OCR source paired with PDF-derived line geometry for layout-aware stages."""

    ocr_source: DocumentOcrSource
    layout_context: PdfBackedDocumentLayoutContext


async def load_document_ocr_source(
    session: AsyncSession,
    *,
    document_id: UUID,
) -> DocumentOcrSource:
    """Load the artifact pieces required by OCR-backed downstream pipelines."""

    document = await DocumentsRepository(session).get_for_ocr_source_load(document_id)
    if document is None:
        raise DocumentPipelineDocumentMissing(f"Document {document_id} was not found.")

    artifact = document.artifact
    if artifact is None:
        raise ValueError(f"Document {document_id} does not have an OCR artifact.")
    source_pdf = artifact.source_pdf
    if not isinstance(source_pdf, bytes) or not source_pdf:
        raise ValueError(
            f"Document {document_id} does not have source PDF bytes available."
        )
    content = CanonicalOcrContent.from_persisted(
        markdown=artifact.ocr_markdown,
        blocks=artifact.ocr_blocks_json,
    )
    pdf_line_index = require_pdf_line_index_artifact(
        artifact,
        document_id=document_id,
    )

    return DocumentOcrSource(
        document_id=document_id,
        source_pdf=source_pdf,
        content=content,
        pdf_line_index=pdf_line_index,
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
        layout_context=build_document_layout_context(
            document_id=str(ocr_source.document_id),
            markdown_text=ocr_source.content.markdown,
            ocr_blocks=ocr_source.content.borrow_blocks(),
            pdf_line_index=ocr_source.pdf_line_index,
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
