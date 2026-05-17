from __future__ import annotations

import importlib
from pathlib import Path


DELETED_PACKAGE_SUFFIXES = (
    "models",
    "schemas",
    "repositories",
    "langgraph",
    "tasks",
    "statements",
    "api.routes",
)

DOMAIN_ROOTS = (
    "app.alignment",
    "app.chat",
    "app.documents",
    "app.ingestion",
    "app.projects",
    "app.rag",
    "app.selection",
)

PACKAGE_ROOT_EXPORTS = {
    "app.alignment": {"AlignmentIndexService"},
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
    "app.selection": {"SelectionResolutionService"},
}


def test_deleted_package_import_paths_are_absent() -> None:
    root = Path(__file__).parents[2]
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


def test_key_services_are_importable_from_concrete_modules() -> None:
    from app.alignment.service import AlignmentIndexService
    from app.ingestion.ingest import DocumentIngestService, DocumentOcrEnqueueError
    from app.ingestion.ocr import DocumentOcrService
    from app.ingestion.runtime import OcrRuntimeError, OcrRuntimeManager
    from app.ingestion.statements import StatementExtractionService
    from app.rag.embeddings import embed_query, embed_texts
    from app.rag.indexing import RAGIndexingService
    from app.rag.models import DocumentChunk
    from app.rag.retrieval import RetrievalResult, RetrievalService
    from app.selection.resolution import SelectionResolutionService

    assert AlignmentIndexService is not None
    assert DocumentIngestService is not None
    assert DocumentOcrEnqueueError is not None
    assert DocumentOcrService is not None
    assert OcrRuntimeError is not None
    assert OcrRuntimeManager is not None
    assert StatementExtractionService is not None
    assert DocumentChunk is not None
    assert RAGIndexingService is not None
    assert RetrievalResult is not None
    assert RetrievalService is not None
    assert embed_query is not None
    assert embed_texts is not None
    assert SelectionResolutionService is not None
