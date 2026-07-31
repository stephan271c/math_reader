"""Load immutable OCR source snapshots from stored document artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.alignment.service import (
    AlignmentIndexService,
    AlignmentUnavailableError,
)
from app.documents.alignment.sources import (
    AlignmentReadSource,
    AlignmentSourceOcrNotReadyError,
)
from app.documents.repositories.documents import DocumentsRepository
from app.documents.repositories.artifacts import require_pdf_line_index_artifact
from doc_processing.layout.document_layout import (
    PdfBackedDocumentLayoutContext,
    build_document_layout_context,
)
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import PdfLineIndex
from doc_processing.selection.shards import SelectionAlignmentIndex
from doc_processing.selection.source_hashes import AlignmentSourceHashes

AlignmentMode = Literal["persisted", "dynamic"]
AlignmentFallbackReason = Literal["missing_source_hashes", "alignment_unavailable"]


@dataclass(frozen=True, slots=True)
class DocumentOcrSource:
    """Hydrated canonical OCR content and its stored source provenance."""

    document_id: UUID
    source_pdf_byte_count: int
    content: CanonicalOcrContent
    pdf_line_index: PdfLineIndex
    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None
    source_pdf_sha256: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, UUID):
            raise TypeError("DocumentOcrSource.document_id must be UUID.")
        if (
            not isinstance(self.source_pdf_byte_count, int)
            or isinstance(self.source_pdf_byte_count, bool)
            or self.source_pdf_byte_count <= 0
        ):
            raise ValueError(
                "DocumentOcrSource.source_pdf_byte_count must be a positive integer."
            )
        if not isinstance(self.content, CanonicalOcrContent):
            raise TypeError("DocumentOcrSource.content must be CanonicalOcrContent.")
        if not isinstance(self.pdf_line_index, PdfLineIndex):
            raise TypeError("DocumentOcrSource.pdf_line_index must be PdfLineIndex.")


@dataclass(frozen=True, slots=True)
class PdfBackedOcrLayoutSource:
    """OCR source paired with PDF-derived line geometry for layout-aware stages."""

    ocr_source: DocumentOcrSource
    layout_context: PdfBackedDocumentLayoutContext
    alignment_mode: AlignmentMode
    alignment_fallback_reason: AlignmentFallbackReason | None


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
        source_pdf_byte_count=document.file_size,
        content=content,
        pdf_line_index=pdf_line_index,
        ocr_markdown_sha256=artifact.ocr_markdown_sha256,
        ocr_blocks_sha256=artifact.ocr_blocks_sha256,
        source_pdf_sha256=artifact.source_pdf_sha256,
    )


def build_pdf_backed_ocr_layout_source(
    ocr_source: DocumentOcrSource,
    *,
    alignment_index: SelectionAlignmentIndex | None = None,
    alignment_fallback_reason: AlignmentFallbackReason | None = None,
) -> PdfBackedOcrLayoutSource:
    """Attach PDF line geometry to a stored OCR source snapshot."""

    return PdfBackedOcrLayoutSource(
        ocr_source=ocr_source,
        layout_context=build_document_layout_context(
            document_id=str(ocr_source.document_id),
            markdown_text=ocr_source.content.markdown,
            ocr_blocks=ocr_source.content.borrow_blocks(),
            pdf_line_index=ocr_source.pdf_line_index,
            alignment_index=alignment_index,
        ),
        alignment_mode="persisted" if alignment_index is not None else "dynamic",
        alignment_fallback_reason=alignment_fallback_reason,
    )


async def load_document_ocr_source_with_alignment(
    session: AsyncSession,
    *,
    document_id: UUID,
) -> tuple[
    DocumentOcrSource,
    SelectionAlignmentIndex | None,
    AlignmentFallbackReason | None,
]:
    """Load one OCR snapshot and its complete current persisted alignment cache."""

    ocr_source = await load_document_ocr_source(session, document_id=document_id)
    source_hash_values = (
        ocr_source.ocr_markdown_sha256,
        ocr_source.ocr_blocks_sha256,
        ocr_source.source_pdf_sha256,
    )
    if any(value is None for value in source_hash_values):
        return ocr_source, None, "missing_source_hashes"

    markdown_sha256, blocks_sha256, pdf_sha256 = source_hash_values
    assert markdown_sha256 is not None
    assert blocks_sha256 is not None
    assert pdf_sha256 is not None
    try:
        alignment_source = AlignmentReadSource(
            document_id=ocr_source.document_id,
            ocr_markdown=ocr_source.content.markdown,
            source_hashes=AlignmentSourceHashes(
                ocr_markdown_sha256=markdown_sha256,
                ocr_blocks_sha256=blocks_sha256,
                source_pdf_sha256=pdf_sha256,
            ),
        )
        alignment_index = await AlignmentIndexService().require_current_alignment_index(
            source=alignment_source,
            page_indices={page.page_index for page in ocr_source.pdf_line_index.pages},
            session=session,
        )
    except (AlignmentSourceOcrNotReadyError, AlignmentUnavailableError):
        return ocr_source, None, "alignment_unavailable"
    return ocr_source, alignment_index, None


async def load_pdf_backed_ocr_layout_source(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    document_id: UUID,
) -> PdfBackedOcrLayoutSource:
    """Load OCR artifacts, then build layout context outside the DB session."""

    async with session_factory() as session:
        (
            ocr_source,
            alignment_index,
            fallback_reason,
        ) = await load_document_ocr_source_with_alignment(
            session,
            document_id=document_id,
        )

    return build_pdf_backed_ocr_layout_source(
        ocr_source,
        alignment_index=alignment_index,
        alignment_fallback_reason=fallback_reason,
    )


def alignment_observability_payload(
    source: PdfBackedOcrLayoutSource,
) -> dict[str, str | None]:
    return {
        "alignment_mode": source.alignment_mode,
        "alignment_fallback_reason": source.alignment_fallback_reason,
    }
