"""Stable Celery task names registered for document pipeline workers."""

from __future__ import annotations

DOCUMENT_OCR_TASK_NAME = "app.document_pipeline.tasks.process_document_ocr_task"
DOCUMENT_STATEMENTS_TASK_NAME = (
    "app.document_pipeline.tasks.process_document_statements_task"
)
DOCUMENT_RAG_TASK_NAME = "app.document_pipeline.tasks.process_document_rag_task"

DOCUMENT_METADATA_TASK_NAME = (
    "app.document_pipeline.tasks.process_document_metadata_task"
)
DOCUMENT_METADATA_STARTUP_TASK_NAME = (
    "app.document_pipeline.tasks.retry_document_metadata_on_startup_task"
)

DOCUMENT_PIPELINE_TASK_NAMES = (
    DOCUMENT_METADATA_TASK_NAME,
    DOCUMENT_OCR_TASK_NAME,
    DOCUMENT_STATEMENTS_TASK_NAME,
    DOCUMENT_RAG_TASK_NAME,
)
