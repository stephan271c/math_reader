"""Helpers for turning persisted PDF artifacts into route responses."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from fastapi import Response

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.repositories.documents import SourcePdfReadRow


@dataclass(frozen=True, slots=True)
class ServableDocumentPdf:
    """Persisted PDF bytes that have passed route-level response validation."""

    document_id: UUID
    filename: str
    media_type: str
    content: bytes

    def __post_init__(self) -> None:
        if self.media_type != "application/pdf":
            raise DocumentSelectionInvariantError(
                f"Malformed persisted PDF artifact for document_id={self.document_id}: "
                "media_type is not application/pdf."
            )
        if not self.content or not self.content.startswith(b"%PDF"):
            raise DocumentSelectionInvariantError(
                f"Malformed persisted PDF artifact for document_id={self.document_id}: "
                "source_pdf does not look like a PDF."
            )

    def to_response(self) -> Response:
        """Build the inline validated-PDF response used by PDF routes."""
        return Response(
            content=self.content,
            media_type=self.media_type,
            headers={
                "Content-Disposition": f'inline; filename="{self.filename}"',
            },
        )


def source_pdf(row: SourcePdfReadRow) -> ServableDocumentPdf | None:
    """Return the original uploaded PDF artifact if it is stored."""
    if row.source_pdf is None:
        return None
    return ServableDocumentPdf(
        document_id=row.document_id,
        filename=row.filename,
        media_type=row.media_type,
        content=row.source_pdf,
    )
