from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path

from doc_processing.research_pipeline import workspace


def test_research_does_not_import_application():
    root = Path(workspace.__file__).parent
    violations = []
    for path in sorted(root.rglob("*.py")):
        package = "doc_processing.research_pipeline"
        relative_parent = path.relative_to(root).parent.parts
        if relative_parent:
            package += "." + ".".join(relative_parent)
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level:
                    module = resolve_name("." * node.level + module, package)
                modules = [module, *(f"{module}.{alias.name}" for alias in node.names)]
            else:
                continue
            violations.extend(
                f"{path}:{node.lineno}: {module}"
                for module in modules
                if module == "app" or module.startswith("app.")
            )
    assert not violations, "\n".join(violations)
