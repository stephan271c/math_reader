from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Literal

from tests.safety import TEST_SUBPROCESS_TIMEOUT_SECONDS, sanitized_subprocess_env


def run_json_probe(code: str) -> dict[str, object]:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        check=True,
        capture_output=True,
        env=sanitized_subprocess_env(),
        text=True,
        timeout=TEST_SUBPROCESS_TIMEOUT_SECONDS,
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


@dataclass(frozen=True)
class ImportViolation:
    path: Path
    line: int
    kind: Literal["import", "from", "call"]
    name: str
    rendered: str

    def __str__(self) -> str:
        return self.rendered


@dataclass(frozen=True)
class AllowedModuleImport:
    module: str
    path: Path


@dataclass(frozen=True)
class AllowedPathPrefixImport:
    module: str
    path_parts_prefix: tuple[str, ...]
    allow_submodules: bool = True


@dataclass(frozen=True)
class AllowedExactImportFrom:
    module: str
    path: Path
    imported_names: frozenset[str]


AllowedImport = AllowedModuleImport | AllowedPathPrefixImport | AllowedExactImportFrom


def _matches_prefix(name: str, prefixes: set[str]) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


def _matches_module(
    name: str,
    module: str,
    *,
    allow_submodules: bool,
) -> bool:
    return name == module or (allow_submodules and name.startswith(module + "."))


def _path_module_parts(path: Path, *, relative_to: Path) -> tuple[str, ...]:
    relative_path = path.relative_to(relative_to).with_suffix("")
    parts = relative_path.parts
    if parts[-1] == "__init__":
        return parts[:-1]
    return parts


def _resolve_relative_import_from(
    path: Path,
    node: ast.ImportFrom,
    *,
    relative_to: Path,
) -> str | None:
    module_parts = _path_module_parts(path, relative_to=relative_to)
    package_parts = module_parts if path.stem == "__init__" else module_parts[:-1]
    if node.level > len(package_parts):
        return None

    base_parts = package_parts[: len(package_parts) - node.level + 1]
    if node.module:
        base_parts += tuple(node.module.split("."))
    return ".".join(base_parts)


def _allowance_matches_path(
    allowance: AllowedImport,
    path: Path,
    *,
    relative_to: Path,
) -> bool:
    if isinstance(allowance, AllowedPathPrefixImport):
        relative_parts = path.relative_to(relative_to).parts
        return relative_parts[: len(allowance.path_parts_prefix)] == (
            allowance.path_parts_prefix
        )
    return path == allowance.path


def _allowance_matches_import_name(
    allowance: AllowedImport,
    path: Path,
    name: str,
    *,
    relative_to: Path,
) -> bool:
    if isinstance(allowance, AllowedExactImportFrom):
        return False
    allow_submodules = (
        allowance.allow_submodules
        if isinstance(allowance, AllowedPathPrefixImport)
        else False
    )
    return _allowance_matches_path(
        allowance, path, relative_to=relative_to
    ) and _matches_module(
        name,
        allowance.module,
        allow_submodules=allow_submodules,
    )


def _allowance_matches_import_from(
    allowance: AllowedImport,
    path: Path,
    node: ast.ImportFrom,
    *,
    relative_to: Path,
) -> bool:
    if node.level != 0:
        return False
    if not _allowance_matches_path(allowance, path, relative_to=relative_to):
        return False
    if isinstance(allowance, AllowedExactImportFrom):
        return (
            node.module == allowance.module
            and frozenset(alias.name for alias in node.names)
            == allowance.imported_names
        )
    allow_submodules = (
        allowance.allow_submodules
        if isinstance(allowance, AllowedPathPrefixImport)
        else False
    )
    if not _matches_module(
        node.module or "",
        allowance.module,
        allow_submodules=allow_submodules,
    ):
        return False
    return True


def _is_import_name_allowed(
    path: Path,
    name: str,
    *,
    relative_to: Path,
    allowed_imports: tuple[AllowedImport, ...],
) -> bool:
    return any(
        _allowance_matches_import_name(
            allowance,
            path,
            name,
            relative_to=relative_to,
        )
        for allowance in allowed_imports
    )


def collect_forbidden_imports(
    paths: list[Path],
    forbidden_prefixes: set[str],
    *,
    relative_to: Path,
    allowed_imports: tuple[AllowedImport, ...] = (),
    resolve_relative_imports: bool = False,
) -> list[ImportViolation]:
    violations: list[ImportViolation] = []

    for path in paths:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = str(path.relative_to(relative_to))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if _matches_prefix(name, forbidden_prefixes) and not (
                        _is_import_name_allowed(
                            path,
                            name,
                            relative_to=relative_to,
                            allowed_imports=allowed_imports,
                        )
                    ):
                        violations.append(
                            ImportViolation(
                                path=path,
                                line=node.lineno,
                                kind="import",
                                name=name,
                                rendered=f"{rel}:{node.lineno} import {name}",
                            )
                        )
            if isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    if not resolve_relative_imports:
                        continue
                    module = _resolve_relative_import_from(
                        path,
                        node,
                        relative_to=relative_to,
                    )
                    if module is None:
                        continue
                else:
                    if any(
                        _allowance_matches_import_from(
                            allowance,
                            path,
                            node,
                            relative_to=relative_to,
                        )
                        for allowance in allowed_imports
                    ):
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
                    if _matches_prefix(name, forbidden_prefixes) and not (
                        _is_import_name_allowed(
                            path,
                            name,
                            relative_to=relative_to,
                            allowed_imports=allowed_imports,
                        )
                    ):
                        violations.append(
                            ImportViolation(
                                path=path,
                                line=node.lineno,
                                kind="from",
                                name=name,
                                rendered=(
                                    f"{rel}:{node.lineno} from {module} import ..."
                                ),
                            )
                        )
                        break

    return violations


def collect_sys_path_insert_calls(
    paths: list[Path],
    *,
    relative_to: Path,
    allowed_paths: set[Path] | frozenset[Path] = frozenset(),
) -> list[ImportViolation]:
    violations: list[ImportViolation] = []

    for path in paths:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = str(path.relative_to(relative_to))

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
            if path in allowed_paths:
                continue
            violations.append(
                ImportViolation(
                    path=path,
                    line=node.lineno,
                    kind="call",
                    name="sys.path.insert",
                    rendered=f"{rel}:{node.lineno} sys.path.insert(...)",
                )
            )

    return violations
