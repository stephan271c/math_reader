"""Persistence boundary for document source and derived artifacts."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import exists, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.results import dml_rowcount
from app.documents.models import Document, DocumentArtifact
from doc_processing.layout.artifacts.ocr_blocks import OcrBlocksPayload
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    PdfLineIndex,
)
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot


def require_ocr_markdown_artifact(
    artifact: DocumentArtifact | None,
    *,
    document_id: UUID,
) -> DocumentArtifact:
    """Require the OCR markdown needed by markdown-only document readers."""

    if (
        artifact is None
        or not isinstance(artifact.ocr_markdown, str)
        or not artifact.ocr_markdown.strip()
    ):
        raise ValueError(
            f"Document {document_id} does not have an OCR artifact available "
            "with OCR markdown."
        )
    return artifact


def require_ocr_source_artifact(
    artifact: DocumentArtifact | None,
    *,
    document_id: UUID,
) -> DocumentArtifact:
    """Require the complete source material needed to build page alignment."""

    artifact = require_ocr_text_artifact(artifact, document_id=document_id)
    if not isinstance(artifact.source_pdf, bytes) or not artifact.source_pdf:
        raise ValueError(
            f"Document {document_id} does not have source PDF bytes available."
        )
    return artifact


def require_ocr_text_artifact(
    artifact: DocumentArtifact | None,
    *,
    document_id: UUID,
) -> DocumentArtifact:
    """Require OCR markdown plus block JSON for text/geometry consumers."""

    artifact = require_ocr_markdown_artifact(artifact, document_id=document_id)
    if artifact.ocr_blocks_json is None:
        raise ValueError(f"Document {document_id} does not have OCR blocks available.")
    return artifact


class DocumentPdfLineIndexUnavailableError(ValueError):
    """A pre-index-artifact OCR row must be repaired by retrying OCR once."""


class DocumentPdfLineIndexStaleError(ValueError):
    """Stored PDF geometry does not belong to the current source revision."""


class DocumentPdfLineIndexInvariantError(ValueError):
    """Current application-written PDF geometry cannot be mechanically hydrated."""


def require_current_pdf_line_index_metadata(
    artifact: DocumentArtifact,
    *,
    document_id: UUID,
) -> None:
    """Require complete, current PDF-line-index provenance without hydration."""

    payload = artifact.pdf_line_index_json
    version = artifact.pdf_line_index_version
    field_presence = (
        payload is not None,
        version is not None,
    )
    if not any(field_presence):
        raise DocumentPdfLineIndexUnavailableError(
            f"Document {document_id} OCR artifact predates the persisted PDF line "
            "index; retry OCR once to repair it."
        )
    if not all(field_presence):
        raise DocumentPdfLineIndexInvariantError(
            f"Document {document_id} has partially populated PDF line index metadata."
        )
    assert payload is not None
    assert version is not None
    if version != PDF_LINE_INDEX_VERSION:
        raise DocumentPdfLineIndexStaleError(
            f"Document {document_id} PDF line index version {version} is not "
            f"supported; expected {PDF_LINE_INDEX_VERSION}."
        )


def require_pdf_line_index_artifact(
    artifact: DocumentArtifact,
    *,
    document_id: UUID,
) -> PdfLineIndex:
    """Hydrate the canonical index or require an explicit OCR repair boundary."""

    require_current_pdf_line_index_metadata(artifact, document_id=document_id)
    payload = artifact.pdf_line_index_json
    assert payload is not None
    try:
        return PdfLineIndex.from_payload(payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise DocumentPdfLineIndexInvariantError(
            f"Document {document_id} has an invalid current PDF line index."
        ) from exc


class DocumentArtifactRepository:
    """Writes document artifacts; callers own the surrounding transaction."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_ocr_revision(self, document_id: UUID) -> int | None:
        return await self.session.scalar(
            select(DocumentArtifact.ocr_revision).where(
                DocumentArtifact.document_id == document_id
            )
        )

    async def create_artifact(
        self,
        *,
        document_id: UUID,
        source_pdf: bytes | None = None,
        ocr_markdown: str | None = None,
        ocr_blocks_json: OcrBlocksPayload | None = None,
        rag_manifest_json: dict[str, Any] | None = None,
    ) -> DocumentArtifact:
        """Create the artifact row for a document."""

        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=source_pdf,
            ocr_markdown=ocr_markdown,
            ocr_blocks_json=ocr_blocks_json,
            rag_manifest_json=rag_manifest_json,
        )
        self.session.add(artifact)
        await self.session.flush()
        return artifact

    async def get_artifact(self, document_id: UUID) -> DocumentArtifact | None:
        return await self.session.get(DocumentArtifact, document_id)

    async def get_required_ocr_markdown_artifact(
        self,
        document_id: UUID,
    ) -> DocumentArtifact:
        artifact = await self.get_artifact(document_id)
        return require_ocr_markdown_artifact(artifact, document_id=document_id)

    async def get_required_ocr_source_artifact(
        self,
        document_id: UUID,
    ) -> DocumentArtifact:
        artifact = await self.get_artifact(document_id)
        return require_ocr_source_artifact(artifact, document_id=document_id)

    async def get_required_ocr_text_artifact(
        self,
        document_id: UUID,
    ) -> DocumentArtifact:
        artifact = await self.get_artifact(document_id)
        return require_ocr_text_artifact(artifact, document_id=document_id)

    async def get_or_create_artifact(self, document_id: UUID) -> DocumentArtifact:
        artifact = await self.get_artifact(document_id)
        if artifact is None:
            artifact = DocumentArtifact(document_id=document_id)
            self.session.add(artifact)
            await self.session.flush()
            await self.session.refresh(artifact)
        return artifact

    async def store_ocr_success_artifact_if_generation_current(
        self,
        *,
        document_id: UUID,
        expected_pipeline_generation_id: UUID,
        source: AlignmentSourceSnapshot,
        pdf_line_index: PdfLineIndex,
    ) -> bool:
        """Publish one atomic OCR bundle under generation and PDF-presence fences."""

        if source.pipeline_generation_id != expected_pipeline_generation_id:
            return False
        result = await self.session.execute(
            update(DocumentArtifact)
            .where(
                DocumentArtifact.document_id == document_id,
                DocumentArtifact.source_pdf.is_not(None),
                exists(
                    select(Document.id).where(
                        Document.id == document_id,
                        Document.pipeline_generation_id
                        == expected_pipeline_generation_id,
                    )
                ),
            )
            .values(
                ocr_markdown=source.content.markdown,
                ocr_blocks_json=source.content.borrow_blocks(),
                pdf_line_index_json=pdf_line_index.to_payload(),
                pdf_line_index_version=PDF_LINE_INDEX_VERSION,
                ocr_revision=DocumentArtifact.ocr_revision + 1,
                rag_manifest_json=None,
            )
        )
        if dml_rowcount(result) != 1:
            return False
        await self.session.flush()
        return True

    async def store_annotated_pdf(
        self,
        *,
        document_id: UUID,
        annotated_pdf: bytes,
    ) -> DocumentArtifact:
        """Store a display PDF copy without changing source PDF provenance."""

        artifact = await self.get_or_create_artifact(document_id)
        artifact.annotated_pdf = annotated_pdf
        artifact.annotation_revision += 1
        await self.session.flush()
        await self.session.refresh(artifact)
        return artifact

    async def clear_annotated_pdf(self, *, document_id: UUID) -> DocumentArtifact:
        """Clear the display PDF copy without changing source PDF provenance."""

        artifact = await self.get_or_create_artifact(document_id)
        artifact.annotated_pdf = None
        artifact.annotation_revision += 1
        await self.session.flush()
        await self.session.refresh(artifact)
        return artifact
