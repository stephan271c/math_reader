from __future__ import annotations

import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOC_PROCESSING_ROOT = PROJECT_ROOT / "doc_processing"
TESTS_ROOT = PROJECT_ROOT / "tests"
PIPELINE_ROOT = DOC_PROCESSING_ROOT / "research_pipeline"
LATEX_UTILS_ROOT = DOC_PROCESSING_ROOT / "latex_utils"
APP_ROOT = PROJECT_ROOT / "app"
DOCUMENT_PIPELINE_ROOT = DOC_PROCESSING_ROOT / "document_pipeline"


def _iter_pipeline_python_files() -> list[Path]:
    return sorted(path for path in PIPELINE_ROOT.rglob("*.py") if path.is_file())


def _iter_non_research_doc_processing_python_files() -> list[Path]:
    return sorted(
        path
        for path in DOC_PROCESSING_ROOT.rglob("*.py")
        if path.is_file() and PIPELINE_ROOT not in path.parents
    )


def _iter_app_python_files() -> list[Path]:
    return sorted(path for path in APP_ROOT.rglob("*.py") if path.is_file())


def _iter_repo_python_files() -> list[Path]:
    return sorted(
        path
        for root in (DOC_PROCESSING_ROOT, TESTS_ROOT)
        for path in root.rglob("*.py")
        if path.is_file()
    )


def _relative_path(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT))


def _collect_forbidden_imports(
    paths: list[Path], forbidden_prefixes: set[str]
) -> list[str]:
    violations: list[str] = []

    for path in paths:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = _relative_path(path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if any(
                        name == prefix or name.startswith(prefix + ".")
                        for prefix in forbidden_prefixes
                    ):
                        violations.append(f"{rel}:{node.lineno} import {name}")
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if any(
                    module == prefix or module.startswith(prefix + ".")
                    for prefix in forbidden_prefixes
                ):
                    violations.append(f"{rel}:{node.lineno} from {module} import ...")

    return violations


def test_legacy_document_pipeline_package_is_absent() -> None:
    assert not DOCUMENT_PIPELINE_ROOT.exists()


def test_pipeline_does_not_use_absolute_research_pipeline_imports() -> None:
    violations = _collect_forbidden_imports(
        _iter_pipeline_python_files(),
        {"doc_processing.research_pipeline"},
    )
    assert not violations, "Absolute pipeline imports are forbidden:\n" + "\n".join(
        violations
    )


def test_shared_doc_processing_packages_do_not_import_research_pipeline() -> None:
    violations = _collect_forbidden_imports(
        _iter_non_research_doc_processing_python_files(),
        {"doc_processing.research_pipeline"},
    )
    assert not violations, (
        "Shared doc_processing packages must not import research_pipeline:\n"
        + "\n".join(violations)
    )


def test_app_does_not_import_research_pipeline() -> None:
    violations = _collect_forbidden_imports(
        _iter_app_python_files(),
        {"doc_processing.research_pipeline"},
    )
    assert not violations, (
        "app packages must not import research_pipeline:\n" + "\n".join(violations)
    )


def test_pipeline_does_not_bootstrap_sys_path() -> None:
    violations: list[str] = []

    for path in _iter_pipeline_python_files():
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = _relative_path(path)

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not isinstance(func, ast.Attribute) or func.attr != "insert":
                continue
            value = func.value
            if not isinstance(value, ast.Attribute) or value.attr != "path":
                continue
            if not isinstance(value.value, ast.Name) or value.value.id != "sys":
                continue
            violations.append(f"{rel}:{node.lineno} sys.path.insert(...)")

    assert not violations, (
        "sys.path bootstrap is forbidden in pipeline modules:\n" + "\n".join(violations)
    )


def test_pipeline_does_not_import_legacy_tex_parser_modules() -> None:
    violations: list[str] = []
    forbidden = {
        "doc_processing.research_pipeline.s02_tex_extract.statement_parser",
        "doc_processing.research_pipeline.s02_tex_extract.reference_parser",
    }

    for path in _iter_pipeline_python_files():
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = _relative_path(path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if any(
                        name == prefix or name.startswith(prefix + ".")
                        for prefix in forbidden
                    ):
                        violations.append(f"{rel}:{node.lineno} import {name}")
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if any(
                    module == prefix or module.startswith(prefix + ".")
                    for prefix in forbidden
                ):
                    violations.append(f"{rel}:{node.lineno} from {module} import ...")

    assert not violations, "Legacy TeX parser imports are forbidden:\n" + "\n".join(
        violations
    )


def test_latex_utils_does_not_depend_on_pipeline_modules() -> None:
    violations: list[str] = []

    for path in sorted(LATEX_UTILS_ROOT.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = str(path.relative_to(LATEX_UTILS_ROOT.parent))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name == "doc_processing.research_pipeline" or name.startswith(
                        "doc_processing.research_pipeline."
                    ):
                        violations.append(f"{rel}:{node.lineno} import {name}")
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "doc_processing.research_pipeline" or module.startswith(
                    "doc_processing.research_pipeline."
                ):
                    violations.append(f"{rel}:{node.lineno} from {module} import ...")

    assert not violations, (
        "latex_utils must not depend on pipeline modules:\n" + "\n".join(violations)
    )


def test_removed_latex_utils_shim_imports_are_forbidden() -> None:
    legacy_modules = {
        "doc_processing.latex_utils.bibliography",
        "doc_processing.latex_utils.core",
        "doc_processing.latex_utils.environment_discovery",
        "doc_processing.latex_utils.grammar",
        "doc_processing.latex_utils.label_classification",
        "doc_processing.latex_utils.latex_structure",
        "doc_processing.latex_utils.reference_expansion",
        "doc_processing.latex_utils.reference_mentions",
        "doc_processing.latex_utils.reference_normalization",
        "doc_processing.latex_utils.reference_parsing",
        "doc_processing.latex_utils.reference_semantics",
        "doc_processing.latex_utils.statement_text",
        "doc_processing.latex_utils.tex_normalization",
    }
    violations = _collect_forbidden_imports(_iter_repo_python_files(), legacy_modules)

    assert not violations, (
        "Removed latex_utils shim imports are forbidden:\n" + "\n".join(violations)
    )
