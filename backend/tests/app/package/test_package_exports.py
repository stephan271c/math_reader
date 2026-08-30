from __future__ import annotations

import importlib
import inspect


def test_key_services_are_importable_from_concrete_modules() -> None:
    expected_classes = {
        "app.documents.alignment.reader": {"AlignmentIndexReader"},
        "app.documents.alignment.rebuild": {"AlignmentIndexRebuilder"},
        "app.ingestion.ingest": {"DocumentIngestService"},
        "app.ingestion.ocr": {"DocumentOcrService"},
        "app.ingestion.ocr_providers.glm_runtime": {"GlmOcrRuntimeManager"},
        "app.ingestion.statements": {"StatementExtractionService"},
        "app.documents.selection.resolution": {"SelectionResolutionService"},
        "app.rag.indexing": {"RAGIndexingService"},
        "app.rag.embeddings": {"EmbeddingModelCache"},
        "app.rag.models": {"DocumentChunk"},
        "app.rag.retrieval": {"RetrievalService"},
        "app.rag.retrieval_results": {"RetrievalResult"},
    }
    expected_exceptions = {
        "app.ingestion.exceptions": {"DocumentOcrEnqueueError"},
        "app.ingestion.ocr_providers.glm_runtime": {"GlmOcrRuntimeError"},
        "app.rag.chunk_contracts": {"RAGChunkContractError"},
    }
    expected_functions: dict[str, set[str]] = {}

    for module_name, class_names in expected_classes.items():
        module = importlib.import_module(module_name)
        for class_name in class_names:
            value = getattr(module, class_name)
            assert inspect.isclass(value), f"{module_name}.{class_name} is not a class"

    for module_name, exception_names in expected_exceptions.items():
        module = importlib.import_module(module_name)
        for exception_name in exception_names:
            value = getattr(module, exception_name)
            assert inspect.isclass(value)
            assert issubclass(value, Exception)

    for module_name, function_names in expected_functions.items():
        module = importlib.import_module(module_name)
        for function_name in function_names:
            value = getattr(module, function_name)
            assert inspect.isfunction(value)
