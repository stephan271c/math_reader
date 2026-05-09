"""Compatibility exports for document statement and RAG Celery tasks."""

from app.rag.tasks import (
    enqueue_document_rag,
    process_document_rag,
    process_document_rag_task,
)
from app.statements.tasks import (
    enqueue_document_statements,
    process_document_statements,
    process_document_statements_task,
)

__all__ = [
    "enqueue_document_rag",
    "enqueue_document_statements",
    "process_document_rag",
    "process_document_rag_task",
    "process_document_statements",
    "process_document_statements_task",
]
