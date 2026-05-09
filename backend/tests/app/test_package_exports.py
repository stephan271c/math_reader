from app.ingestion import (
    DocumentIngestService,
    DocumentOcrEnqueueError,
    DocumentOcrService,
    OcrRuntimeError,
    OcrRuntimeManager,
)
from app.rag import RAGIndexingService, RetrievalResult, RetrievalService, embed_query, embed_texts
from app.selection import SelectionResolutionService
from app.statements import StatementPipelineService


def test_domain_package_exports_are_importable() -> None:
    assert DocumentIngestService is not None
    assert DocumentOcrEnqueueError is not None
    assert DocumentOcrService is not None
    assert OcrRuntimeError is not None
    assert OcrRuntimeManager is not None
    assert RAGIndexingService is not None
    assert RetrievalResult is not None
    assert RetrievalService is not None
    assert embed_query is not None
    assert embed_texts is not None
    assert SelectionResolutionService is not None
    assert StatementPipelineService is not None
