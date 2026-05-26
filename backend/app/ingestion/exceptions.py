from __future__ import annotations

from uuid import UUID

from app.core.exceptions import ServiceUnavailableError


class DocumentOcrEnqueueError(ServiceUnavailableError):
    def __init__(self, document_id: UUID) -> None:
        self.document_id = document_id
        super().__init__(
            f"Document {document_id} was saved, but OCR could not be queued. "
            "Check that Redis and the Celery OCR worker are running."
        )
