"""Helpers for turning persisted PDF artifacts into route responses."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from fastapi import Response

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.schemas import DocumentAnnotationMetadata


class DocumentPdfVariant(StrEnum):
    source = "source"
    annotated = "annotated"


@dataclass(frozen=True, slots=True)
class ServableDocumentPdf:
    """Persisted PDF bytes that have passed route-level response validation."""

    document_id: UUID
    filename: str
    content: bytes
    variant: DocumentPdfVariant

    def __post_init__(self) -> None:
        if not self.content or not self.content.startswith(b"%PDF"):
            field_name = f"{self.variant.value}_pdf"
            raise DocumentSelectionInvariantError(
                f"Malformed persisted PDF artifact for document_id={self.document_id}: "
                f"{field_name} does not look like a PDF."
            )

    def to_response(self) -> Response:
        """Build the inline ``application/pdf`` response used by PDF routes."""
        return Response(
            content=self.content,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'inline; filename="{self.filename}"',
            },
        )


def annotation_metadata(document_id: UUID, artifact) -> DocumentAnnotationMetadata:
    """Expose annotation state after save/reset without returning PDF bytes."""
    return DocumentAnnotationMetadata(
        document_id=document_id,
        annotation_revision=artifact.annotation_revision,
        annotated_pdf_sha256=artifact.annotated_pdf_sha256,
        has_annotated_pdf=artifact.annotated_pdf is not None,
    )


def current_pdf(document) -> ServableDocumentPdf | None:
    """Return annotated PDF when present; otherwise fall back to the source upload."""
    if document.artifact is None:
        return None
    annotated_pdf = document.artifact.annotated_pdf
    if annotated_pdf is not None:
        return ServableDocumentPdf(
            document_id=document.id,
            filename=document.original_filename,
            content=annotated_pdf,
            variant=DocumentPdfVariant.annotated,
        )
    return source_pdf(document)


def source_pdf(document) -> ServableDocumentPdf | None:
    """Return the original uploaded PDF artifact if it is stored."""
    if document.artifact is None or document.artifact.source_pdf is None:
        return None
    return ServableDocumentPdf(
        document_id=document.id,
        filename=document.original_filename,
        content=document.artifact.source_pdf,
        variant=DocumentPdfVariant.source,
    )
