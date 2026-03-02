from __future__ import annotations

import ast
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parent.parent / "scripts" / "pipeline"


def _iter_pipeline_python_files() -> list[Path]:
    return sorted(path for path in PIPELINE_ROOT.rglob("*.py") if path.is_file())


def _relative_path(path: Path) -> str:
    return str(path.relative_to(PIPELINE_ROOT.parent.parent))


def test_pipeline_does_not_use_absolute_scripts_pipeline_imports() -> None:
    violations: list[str] = []

    for path in _iter_pipeline_python_files():
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = _relative_path(path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name == "scripts.pipeline" or name.startswith("scripts.pipeline."):
                        violations.append(f"{rel}:{node.lineno} import {name}")
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "scripts.pipeline" or module.startswith("scripts.pipeline."):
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
