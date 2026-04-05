from __future__ import annotations

import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOC_PROCESSING_ROOT = PROJECT_ROOT / "doc_processing"
PIPELINE_ROOT = DOC_PROCESSING_ROOT / "research_pipeline"
LATEX_UTILS_ROOT = DOC_PROCESSING_ROOT / "latex_utils"


def _iter_pipeline_python_files() -> list[Path]:
    return sorted(path for path in PIPELINE_ROOT.rglob("*.py") if path.is_file())


def _relative_path(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT))


def test_pipeline_does_not_use_absolute_research_pipeline_imports() -> None:
    violations: list[str] = []

    for path in _iter_pipeline_python_files():
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = _relative_path(path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name == "doc_processing.research_pipeline" or name.startswith("doc_processing.research_pipeline."):
                        violations.append(f"{rel}:{node.lineno} import {name}")
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "doc_processing.research_pipeline" or module.startswith("doc_processing.research_pipeline."):
                    violations.append(f"{rel}:{node.lineno} from {module} import ...")

    assert not violations, "Absolute pipeline imports are forbidden:\n" + "\n".join(violations)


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

    assert not violations, "sys.path bootstrap is forbidden in pipeline modules:\n" + "\n".join(violations)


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
                    if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden):
                        violations.append(f"{rel}:{node.lineno} import {name}")
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if any(module == prefix or module.startswith(prefix + ".") for prefix in forbidden):
                    violations.append(f"{rel}:{node.lineno} from {module} import ...")

    assert not violations, "Legacy TeX parser imports are forbidden:\n" + "\n".join(violations)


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
                    if name == "doc_processing.research_pipeline" or name.startswith("doc_processing.research_pipeline."):
                        violations.append(f"{rel}:{node.lineno} import {name}")
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "doc_processing.research_pipeline" or module.startswith("doc_processing.research_pipeline."):
                    violations.append(f"{rel}:{node.lineno} from {module} import ...")

    assert not violations, "latex_utils must not depend on pipeline modules:\n" + "\n".join(violations)
