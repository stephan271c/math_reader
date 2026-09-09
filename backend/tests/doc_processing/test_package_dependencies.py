from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path


BACKEND_ROOT = Path(__file__).parents[2]
PROCESSING_ROOT = BACKEND_ROOT / "doc_processing"
FORBIDDEN_PACKAGES = ("app", "research_pipeline", "doc_processing.research_pipeline")


def test_processing_does_not_import_application_or_research_modules() -> None:
    violations: list[str] = []

    for path in sorted(PROCESSING_ROOT.rglob("*.py")):
        relative_path = path.relative_to(BACKEND_ROOT)
        if relative_path.parts[:2] == ("doc_processing", "research_pipeline"):
            continue
        package = ".".join(relative_path.parts[:-1])
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level:
                    module = resolve_name("." * node.level + module, package)
                modules = [module, *(f"{module}.{alias.name}" for alias in node.names)]
            else:
                continue
            for module in modules:
                if any(
                    module == forbidden or module.startswith(f"{forbidden}.")
                    for forbidden in FORBIDDEN_PACKAGES
                ):
                    violations.append(f"{relative_path}:{node.lineno}: {module}")

    assert violations == [], "Forbidden processing imports:\n" + "\n".join(violations)
