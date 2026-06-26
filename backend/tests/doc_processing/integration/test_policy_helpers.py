from __future__ import annotations

from pathlib import Path

from tests.doc_processing.integration.policy_helpers import (
    AllowedImport,
    AllowedExactImportFrom,
    AllowedPathPrefixImport,
    ImportViolation,
    collect_forbidden_imports,
)


def _collect_for_source(
    source: str,
    *,
    path: Path,
    relative_to: Path,
    forbidden_prefixes: set[str],
    allowed_imports: tuple[AllowedImport, ...] = (),
    resolve_relative_imports: bool = False,
) -> list[ImportViolation]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return collect_forbidden_imports(
        [path],
        forbidden_prefixes,
        relative_to=relative_to,
        allowed_imports=allowed_imports,
        resolve_relative_imports=resolve_relative_imports,
    )


def test_import_from_symbol_is_checked_as_module_and_imported_symbol(
    tmp_path: Path,
) -> None:
    source = "from package import symbol\n"
    path = tmp_path / "example.py"

    module_violations = _collect_for_source(
        source,
        path=path,
        relative_to=tmp_path,
        forbidden_prefixes={"package"},
    )
    symbol_violations = _collect_for_source(
        source,
        path=path,
        relative_to=tmp_path,
        forbidden_prefixes={"package.symbol"},
    )

    assert [violation.name for violation in module_violations] == ["package"]
    assert [violation.name for violation in symbol_violations] == ["package.symbol"]


def test_relative_imports_are_skipped_by_default(tmp_path: Path) -> None:
    path = tmp_path / "doc_processing" / "layout" / "example.py"

    assert (
        _collect_for_source(
            "from ..extraction.statement_spans import recover_statement_spans\n",
            path=path,
            relative_to=tmp_path,
            forbidden_prefixes={"doc_processing.extraction.statement_spans"},
        )
        == []
    )


def test_relative_imports_can_be_resolved_before_policy_check(
    tmp_path: Path,
) -> None:
    path = tmp_path / "doc_processing" / "layout" / "example.py"
    violations = _collect_for_source(
        "\n".join(
            [
                "from ..extraction.statement_spans import recover_statement_spans",
                "from ..extraction import statement_offsets",
            ]
        ),
        path=path,
        relative_to=tmp_path,
        forbidden_prefixes={
            "doc_processing.extraction.statement_offsets",
            "doc_processing.extraction.statement_spans",
        },
        resolve_relative_imports=True,
    )

    assert [
        (violation.line, violation.kind, violation.name) for violation in violations
    ] == [
        (1, "from", "doc_processing.extraction.statement_spans"),
        (2, "from", "doc_processing.extraction.statement_offsets"),
    ]


def test_exact_import_from_allowance_only_allows_that_symbol(tmp_path: Path) -> None:
    path = tmp_path / "allowed.py"
    allowed_imports = (
        AllowedExactImportFrom(
            module="package.module",
            path=path,
            imported_names=frozenset({"Allowed"}),
        ),
    )

    def collect(source: str) -> list[ImportViolation]:
        return _collect_for_source(
            source,
            path=path,
            relative_to=tmp_path,
            forbidden_prefixes={"package.module"},
            allowed_imports=allowed_imports,
        )

    assert collect("from package.module import Allowed\n") == []
    assert collect("import package.module\n") == [
        ImportViolation(
            path=path,
            line=1,
            kind="import",
            name="package.module",
            rendered="allowed.py:1 import package.module",
        )
    ]
    assert collect("from package.module import *\n") == [
        ImportViolation(
            path=path,
            line=1,
            kind="from",
            name="package.module",
            rendered="allowed.py:1 from package.module import ...",
        )
    ]
    assert collect("from package.module import Allowed, Extra\n") == [
        ImportViolation(
            path=path,
            line=1,
            kind="from",
            name="package.module",
            rendered="allowed.py:1 from package.module import ...",
        )
    ]


def test_exact_import_from_allowance_does_not_leak_to_other_files(
    tmp_path: Path,
) -> None:
    allowed_path = tmp_path / "allowed.py"
    blocked_path = tmp_path / "blocked.py"
    allowed_imports = (
        AllowedExactImportFrom(
            module="package.module",
            path=allowed_path,
            imported_names=frozenset({"Allowed"}),
        ),
    )

    assert (
        _collect_for_source(
            "from package.module import Allowed\n",
            path=allowed_path,
            relative_to=tmp_path,
            forbidden_prefixes={"package.module"},
            allowed_imports=allowed_imports,
        )
        == []
    )
    assert _collect_for_source(
        "from package.module import Allowed\n",
        path=blocked_path,
        relative_to=tmp_path,
        forbidden_prefixes={"package.module"},
        allowed_imports=allowed_imports,
    ) == [
        ImportViolation(
            path=blocked_path,
            line=1,
            kind="from",
            name="package.module",
            rendered="blocked.py:1 from package.module import ...",
        )
    ]


def test_path_prefix_allowance_does_not_leak_outside_prefix(tmp_path: Path) -> None:
    in_prefix_path = tmp_path / "src" / "inside" / "allowed.py"
    outside_path = tmp_path / "src" / "outside" / "blocked.py"
    allowed_imports = (
        AllowedPathPrefixImport(
            module="package.allowed",
            path_parts_prefix=("src", "inside"),
        ),
    )

    assert (
        _collect_for_source(
            "import package.allowed.submodule\n",
            path=in_prefix_path,
            relative_to=tmp_path,
            forbidden_prefixes={"package.allowed"},
            allowed_imports=allowed_imports,
        )
        == []
    )
    assert _collect_for_source(
        "import package.allowed.submodule\n",
        path=outside_path,
        relative_to=tmp_path,
        forbidden_prefixes={"package.allowed"},
        allowed_imports=allowed_imports,
    ) == [
        ImportViolation(
            path=outside_path,
            line=1,
            kind="import",
            name="package.allowed.submodule",
            rendered="src/outside/blocked.py:1 import package.allowed.submodule",
        )
    ]
