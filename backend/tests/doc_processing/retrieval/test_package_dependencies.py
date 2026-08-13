from __future__ import annotations

import ast
from pathlib import Path


RETRIEVAL_ROOT = Path(__file__).parents[3] / "doc_processing" / "retrieval"


def test_lower_level_retrieval_does_not_import_application_modules() -> None:
    application_imports: list[str] = []

    for path in RETRIEVAL_ROOT.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                application_imports.extend(
                    alias.name
                    for alias in node.names
                    if alias.name == "app" or alias.name.startswith("app.")
                )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "app" or module.startswith("app."):
                    application_imports.append(module)

    assert application_imports == []
