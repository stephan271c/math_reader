"""Compatibility exports for OCR Celery tasks."""

from app.ingestion.tasks import enqueue_document_ocr, process_document_ocr_task

__all__ = [
    "enqueue_document_ocr",
    "process_document_ocr_task",
]
