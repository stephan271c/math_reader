from __future__ import annotations

from uuid import UUID

from app.core.exceptions import ServiceUnavailableError


class DocumentOcrEnqueueError(ServiceUnavailableError):
    code = "ocr_enqueue_unavailable"
    message = "OCR could not be queued. Try again later."

    def __init__(self, document_id: UUID) -> None:
        self.document_id = document_id
        super().__init__(details={"document_id": str(document_id)})


class DocumentStatementExtractionEnqueueError(ServiceUnavailableError):
    code = "statement_extraction_enqueue_unavailable"
    message = "Statement extraction could not be queued. Try again later."

    def __init__(self, document_id: UUID) -> None:
        self.document_id = document_id
        super().__init__(details={"document_id": str(document_id)})


class DocumentRagEnqueueError(ServiceUnavailableError):
    code = "rag_enqueue_unavailable"
    message = "Document indexing could not be queued. Try again later."

    def __init__(self, document_id: UUID) -> None:
        self.document_id = document_id
        super().__init__(details={"document_id": str(document_id)})


class DocumentMetadataEnqueueError(ServiceUnavailableError):
    code = "document_metadata_enqueue_unavailable"
    message = "Document search metadata could not be queued. Try again later."

    def __init__(self, document_id: UUID) -> None:
        super().__init__(details={"document_id": str(document_id)})
