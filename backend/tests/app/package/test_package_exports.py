from __future__ import annotations

import importlib
import importlib.util
import inspect
from pathlib import Path


DELETED_PACKAGE_SUFFIXES = (
    "models",
    "schemas",
    "repositories",
    "langgraph",
    "tasks",
    "statements",
    "selection",
    "api.routes",
)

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
        "OcrRuntimeError",
        "OcrRuntimeManager",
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


def test_deleted_package_import_paths_are_absent() -> None:
    root = Path(__file__).parents[3]
    current_file = Path(__file__).resolve()
    deleted_prefixes = tuple(f"app.{suffix}." for suffix in DELETED_PACKAGE_SUFFIXES)

    for search_root in (root / "app", root / "tests" / "app"):
        for path in search_root.rglob("*.py"):
            if path.resolve() == current_file:
                continue
            text = path.read_text(encoding="utf-8")
            stale_imports = [prefix for prefix in deleted_prefixes if prefix in text]
            assert stale_imports == [], (
                f"{path} contains stale imports: {stale_imports}"
            )


def test_domain_package_roots_do_not_reexport_symbols() -> None:
    for module_name in DOMAIN_ROOTS:
        module = importlib.import_module(module_name)
        assert "__all__" not in vars(module)

    for module_name, exported_names in PACKAGE_ROOT_EXPORTS.items():
        module = importlib.import_module(module_name)
        leaked_names = exported_names & vars(module).keys()
        assert leaked_names == set()


def test_chat_agent_compatibility_shims_are_absent() -> None:
    tool_package = importlib.import_module("app.chat.agent.tool")

    assert "__all__" not in vars(tool_package)
    assert "build_pdf_chat_tools" not in vars(tool_package)

    runtime_module = importlib.import_module("app.chat.agent.runtime")
    assert "PDF_CHAT_CHECKPOINT_NS" not in vars(runtime_module)
    assert "pdf_chat_agent_config" not in vars(runtime_module)

    deleted_webapp_module = ".".join(("app", "chat", "agent", "webapp"))
    assert importlib.util.find_spec(deleted_webapp_module) is None


def test_key_services_are_importable_from_concrete_modules() -> None:
    expected_classes = {
        "app.documents.alignment": {"AlignmentIndexService"},
        "app.ingestion.ingest": {"DocumentIngestService"},
        "app.ingestion.ocr": {"DocumentOcrService"},
        "app.ingestion.runtime": {"OcrRuntimeManager"},
        "app.ingestion.statements": {"StatementExtractionService"},
        "app.documents.selection_resolution": {"SelectionResolutionService"},
        "app.rag.indexing": {"RAGIndexingService"},
        "app.rag.models": {"DocumentChunk"},
        "app.rag.retrieval": {"RetrievalService"},
        "app.rag.retrieval_results": {
            "RAGChunkContractError",
            "RetrievalResult",
        },
    }
    expected_exceptions = {
        "app.ingestion.exceptions": {"DocumentOcrEnqueueError"},
        "app.ingestion.runtime": {"OcrRuntimeError"},
    }
    expected_functions = {
        "app.rag.embeddings": {"embed_query", "embed_texts"},
    }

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
