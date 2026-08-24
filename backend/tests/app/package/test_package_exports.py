from __future__ import annotations

import importlib
import inspect


DOMAIN_ROOTS = (
    "app.chat",
    "app.documents",
    "app.ingestion",
    "app.projects",
    "app.rag",
)

PACKAGE_ROOT_EXPORTS = {
    "app.ingestion": {
        "DocumentIngestService",
        "DocumentOcrEnqueueError",
        "DocumentOcrService",
        "GlmOcrRuntimeError",
        "GlmOcrRuntimeManager",
        "StatementExtractionService",
    },
    "app.rag": {
        "DocumentChunk",
        "RAGIndexingService",
        "RetrievalResult",
        "RetrievalService",
        "embed_query",
        "embed_texts",
    },
}

DOCUMENT_NAMESPACE_PACKAGES = {
    "app.documents.alignment": {"reader", "rebuild", "sources"},
    "app.documents.chat_anchors": {"service"},
    "app.documents.repositories": {
        "alignment",
        "artifacts",
        "chat_anchors",
        "documents",
    },
    "app.documents.selection": {
        "resolution",
        "response_drafts",
        "statement_expansion",
    },
    "app.documents.serialization": {"documents", "statements"},
}


def test_domain_namespace_packages_do_not_reexport_symbols() -> None:
    for module_name in DOMAIN_ROOTS:
        module = importlib.import_module(module_name)
        assert "__all__" not in vars(module)

    for module_name, exported_names in PACKAGE_ROOT_EXPORTS.items():
        module = importlib.import_module(module_name)
        leaked_names = exported_names & vars(module).keys()
        assert leaked_names == set()

    for package_name, child_module_names in DOCUMENT_NAMESPACE_PACKAGES.items():
        package = importlib.import_module(package_name)
        assert "__all__" not in vars(package)

        for child_module_name in child_module_names:
            child_module = importlib.import_module(
                f"{package_name}.{child_module_name}"
            )
            child_public_names = {
                name for name in vars(child_module) if not name.startswith("_")
            }
            leaked_names = child_public_names & vars(package).keys()
            assert leaked_names == set()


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
