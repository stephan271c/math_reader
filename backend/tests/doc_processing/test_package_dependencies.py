from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest


BACKEND_ROOT = Path(__file__).parents[2]
PROCESSING_ROOT = BACKEND_ROOT / "doc_processing"
RESEARCH_PACKAGES = ("research_pipeline", "doc_processing.research_pipeline")


@pytest.mark.parametrize(
    ("package_root", "forbidden_packages"),
    [
        (PROCESSING_ROOT, ("app", *RESEARCH_PACKAGES)),
        (BACKEND_ROOT / "app", RESEARCH_PACKAGES),
    ],
)
def test_production_imports_obey_package_boundaries(
    package_root: Path, forbidden_packages: tuple[str, ...]
) -> None:
    violations: list[str] = []

    for path in sorted(package_root.rglob("*.py")):
        relative_path = path.relative_to(BACKEND_ROOT)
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
                    for forbidden in forbidden_packages
                ):
                    violations.append(f"{relative_path}:{node.lineno}: {module}")

    assert violations == [], "Forbidden production imports:\n" + "\n".join(violations)


def test_processing_has_no_research_compatibility_package() -> None:
    assert not (PROCESSING_ROOT / "research_pipeline").exists()
