from __future__ import annotations

import ast
from pathlib import Path


BACKEND_ROOT = Path(__file__).parents[3]
APP_ROOT = BACKEND_ROOT / "app"
RICH_LOCATION_MODULE = "doc_processing.extraction.statement_location_contracts"


def _rich_location_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(
                alias.name
                for alias in node.names
                if alias.name == RICH_LOCATION_MODULE
                or alias.name.startswith(f"{RICH_LOCATION_MODULE}.")
            )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == RICH_LOCATION_MODULE or module.startswith(
                f"{RICH_LOCATION_MODULE}."
            ):
                imports.append(module)
    return imports


def test_application_does_not_import_rich_statement_location_vocabulary() -> None:
    violations = [
        f"{path.relative_to(BACKEND_ROOT)}: {module}"
        for path in APP_ROOT.rglob("*.py")
        for module in _rich_location_imports(path)
    ]

    assert violations == [], (
        "Application modules must consume the lossy production location contract, "
        "not extraction-owned matching methods or boundary evidence."
    )
