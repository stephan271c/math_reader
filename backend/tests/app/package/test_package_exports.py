from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
from collections.abc import Iterator
from pathlib import Path


BACKEND_ROOT = Path(__file__).parents[3]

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

REMOVED_DOCUMENT_FLAT_MODULES = (
    "alignment_repository",
    "alignment_sources",
    "artifact_repository",
    "chat_anchor_repository",
    "chat_anchor_routes",
    "chat_anchor_service",
    "core_routes",
    "pdf_helpers",
    "pdf_routes",
    "repository",
    "route_helpers",
    "selection_resolution",
    "selection_routes",
    "statement_routes",
    "statement_serialization",
)

REMOVED_APPLICATION_CLI_MODULES = (
    "app.rag.reindex",
    "app.rag.search_text_refresh",
)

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


def iter_python_sources() -> Iterator[Path]:
    current_file = Path(__file__).resolve()
    for search_root in (BACKEND_ROOT / "app", BACKEND_ROOT / "tests" / "app"):
        for path in search_root.rglob("*.py"):
            if path.resolve() != current_file:
                yield path


def iter_import_references(path: Path) -> Iterator[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            module_name = _import_from_module_name(path, node)
            if module_name is not None:
                yield module_name
            for alias in node.names:
                if alias.name == "*":
                    continue
                if module_name is None:
                    yield alias.name
                else:
                    yield f"{module_name}.{alias.name}"


def assert_no_import_references(
    forbidden: set[str] | tuple[str, ...],
    *,
    message: str,
) -> None:
    forbidden_refs = set(forbidden)
    stale_imports: list[tuple[Path, str]] = []
    for path in iter_python_sources():
        for reference in iter_import_references(path):
            if any(
                reference == forbidden_ref or reference.startswith(f"{forbidden_ref}.")
                for forbidden_ref in forbidden_refs
            ):
                stale_imports.append((path, reference))

    assert stale_imports == [], message


def disallowed_document_namespace_imports() -> list[str]:
    disallowed_imports: list[str] = []
    for path in iter_python_sources():
        for reference in iter_import_references(path):
            for (
                package_name,
                allowed_child_names,
            ) in DOCUMENT_NAMESPACE_PACKAGES.items():
                package_prefix = f"{package_name}."
                if not reference.startswith(package_prefix):
                    continue

                child_segment = reference.removeprefix(package_prefix).split(".", 1)[0]
                if child_segment not in allowed_child_names:
                    relative_path = path.relative_to(BACKEND_ROOT)
                    disallowed_imports.append(
                        f"{relative_path}: {reference} imports disallowed "
                        f"{package_name} child segment {child_segment!r}"
                    )

    return disallowed_imports


def _import_from_module_name(path: Path, node: ast.ImportFrom) -> str | None:
    if node.level == 0:
        return node.module

    current_package = _module_path(path)
    if path.name != "__init__.py":
        current_package = current_package.rsplit(".", 1)[0]

    parts = current_package.split(".")
    if node.level > 1:
        parts = parts[: -(node.level - 1)]
    if node.module:
        parts.extend(node.module.split("."))
    return ".".join(part for part in parts if part)


def _module_path(path: Path) -> str:
    relative = path.relative_to(BACKEND_ROOT).with_suffix("")
    if relative.name == "__init__":
        relative = relative.parent
    return ".".join(relative.parts)


def test_legacy_compatibility_shims_are_absent() -> None:
    removed_document_modules = {
        f"app.documents.{module_name}" for module_name in REMOVED_DOCUMENT_FLAT_MODULES
    }
    for module_name in removed_document_modules:
        assert importlib.util.find_spec(module_name) is None

    assert_no_import_references(
        {f"app.{suffix}" for suffix in DELETED_PACKAGE_SUFFIXES},
        message="Source contains stale imports for removed app package paths.",
    )
    assert_no_import_references(
        removed_document_modules,
        message="Source contains stale imports for removed document flat modules.",
    )
    for module_name in REMOVED_APPLICATION_CLI_MODULES:
        assert importlib.util.find_spec(module_name) is None

    assert_no_import_references(
        REMOVED_APPLICATION_CLI_MODULES,
        message="Source contains stale imports for removed application CLI modules.",
    )

    tool_package = importlib.import_module("app.chat.agent.tool")
    assert "__all__" not in vars(tool_package)
    assert "build_pdf_chat_tools" not in vars(tool_package)

    runtime_module = importlib.import_module("app.chat.agent.runtime")
    assert "PDF_CHAT_CHECKPOINT_NS" not in vars(runtime_module)
    assert "pdf_chat_agent_config" not in vars(runtime_module)

    assert importlib.util.find_spec("app.chat.agent.webapp") is None


def test_document_namespace_imports_use_allowed_child_modules() -> None:
    assert disallowed_document_namespace_imports() == []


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
