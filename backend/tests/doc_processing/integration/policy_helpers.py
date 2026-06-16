from __future__ import annotations

import ast
from collections.abc import Callable
import json
import subprocess
import sys
import textwrap
from pathlib import Path


def run_json_probe(code: str) -> dict[str, object]:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        parsed = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            "probe did not emit a single JSON object\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        ) from exc
    if not isinstance(parsed, dict):
        raise AssertionError(
            "probe did not emit a single JSON object\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}\n"
            f"parsed:\n{parsed!r}"
        )
    return parsed


def probe_module_symbols(
    module_name: str,
    symbols: tuple[str, ...],
) -> dict[str, object]:
    return run_json_probe(
        f"""
        import importlib
        import json

        module = importlib.import_module({module_name!r})
        symbols = {symbols!r}
        print(json.dumps({{
            symbol: hasattr(module, symbol)
            for symbol in symbols
        }}, sort_keys=True))
        """
    )


def assert_module_symbols_absent(
    module_name: str,
    symbols: tuple[str, ...],
) -> None:
    assert probe_module_symbols(module_name, symbols) == {
        symbol: False for symbol in symbols
    }


def assert_modules_unavailable(module_names: set[str]) -> None:
    ordered_module_names = sorted(module_names)
    spec_absence = run_json_probe(
        f"""
        import importlib.util
        import json

        module_names = {ordered_module_names!r}
        print(json.dumps({{
            module_name: importlib.util.find_spec(module_name) is None
            for module_name in module_names
        }}, sort_keys=True))
        """
    )

    assert spec_absence == {module_name: True for module_name in ordered_module_names}


ImportAllow = Callable[[Path, str], bool]
ImportFromAllow = Callable[[Path, ast.ImportFrom], bool]


def collect_forbidden_imports(
    paths: list[Path],
    forbidden_prefixes: set[str],
    *,
    relative_to: Path,
    allow_import: ImportAllow | None = None,
    allow_import_from: ImportFromAllow | None = None,
) -> list[str]:
    violations: list[str] = []

    def is_forbidden_import(name: str) -> bool:
        return any(
            name == prefix or name.startswith(prefix + ".")
            for prefix in forbidden_prefixes
        )

    for path in paths:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = str(path.relative_to(relative_to))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if is_forbidden_import(name) and not (
                        allow_import is not None and allow_import(path, name)
                    ):
                        violations.append(f"{rel}:{node.lineno} import {name}")
            if isinstance(node, ast.ImportFrom):
                if allow_import_from is not None and allow_import_from(path, node):
                    continue

                module = node.module or ""
                imported_names = {module}
                if module:
                    imported_names.update(
                        f"{module}.{alias.name}"
                        for alias in node.names
                        if alias.name != "*"
                    )

                for name in sorted(imported_names):
                    if not name:
                        continue
                    if is_forbidden_import(name) and not (
                        allow_import is not None and allow_import(path, name)
                    ):
                        violations.append(
                            f"{rel}:{node.lineno} from {module} import ..."
                        )
                        break

    return violations
