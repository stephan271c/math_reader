"""Bounded, optional SyncTeX forward queries for TeX source objects.

The public entry point deliberately copies the selected source tree into a
private temporary workspace.  A final non-draft compiler pass and all SyncTeX
queries happen there, and only compact zero-based page tuples cross the
workspace boundary.  Any expected toolchain or artifact failure produces no
page hints; SyncTeX is an optimization and must not weaken ordinary extraction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from threading import Event
import time
from types import MappingProxyType
from typing import Protocol

from .aux_compiler import _default_runner as _run_bounded_process
from .contracts import (
    MAX_COMPILED_PAGE_HINTS,
    MAX_COMPILED_PAGE_INDEX,
    TexSourceSpan,
)


_ENGINES = ("pdflatex", "lualatex")
_SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"
_PAGE_RE = re.compile(r"^[ \t]*Page:[ \t]*([0-9]{1,6})[ \t]*$", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class SynctexLimits:
    """Resource limits for one optional page-hint pass."""

    max_source_files: int = 10_000
    max_source_bytes: int = 128 * 1024 * 1024
    max_pdf_bytes: int = 64 * 1024 * 1024
    max_synctex_bytes: int = 16 * 1024 * 1024
    max_compile_output_bytes: int = 256 * 1024
    max_query_output_bytes: int = 16 * 1024
    max_generated_workspace_bytes: int = 96 * 1024 * 1024
    max_generated_workspace_files: int = 512
    max_queries: int = 512
    max_records_per_query: int = 32
    max_objects: int = 256
    termination_grace_seconds: float = 1.0

    def __post_init__(self) -> None:
        integer_limits = (
            self.max_source_files,
            self.max_source_bytes,
            self.max_pdf_bytes,
            self.max_synctex_bytes,
            self.max_compile_output_bytes,
            self.max_query_output_bytes,
            self.max_generated_workspace_bytes,
            self.max_generated_workspace_files,
            self.max_queries,
            self.max_records_per_query,
            self.max_objects,
        )
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in integer_limits
        ):
            raise ValueError("SyncTeX integer limits must be positive")
        if self.termination_grace_seconds < 0:
            raise ValueError("SyncTeX termination grace must be non-negative")


@dataclass(frozen=True, slots=True)
class SynctexSourceQuery:
    """One statement or proof whose source span should be queried."""

    object_id: str
    span: TexSourceSpan

    def __post_init__(self) -> None:
        if not isinstance(self.object_id, str) or not self.object_id.strip():
            raise ValueError("SyncTeX query object id must be nonblank")
        if len(self.object_id) > 256:
            raise ValueError("SyncTeX query object id is too long")


@dataclass(frozen=True, slots=True)
class SynctexProcessOutcome:
    """Small runner result shared by compiler and forward-query processes."""

    return_code: int | None
    timed_out: bool
    output: str = ""
    runtime_unavailable: bool = False
    resource_limit: str | None = None
    cancelled: bool = False


class SynctexProcessRunner(Protocol):
    def __call__(
        self,
        *,
        args: Sequence[str],
        cwd: Path,
        environment: Mapping[str, str],
        timeout_seconds: float,
        termination_grace_seconds: float,
        max_output_bytes: int,
        cancellation_event: Event | None,
    ) -> SynctexProcessOutcome: ...


@dataclass(frozen=True, slots=True)
class SynctexPageHints:
    """Private statement/proof page mappings retained after workspace cleanup."""

    statement_page_indices: Mapping[str, tuple[int, ...]]
    proof_page_indices: Mapping[str, tuple[int, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "statement_page_indices",
            MappingProxyType(
                {
                    object_id: tuple(page_indices)
                    for object_id, page_indices in self.statement_page_indices.items()
                }
            ),
        )
        object.__setattr__(
            self,
            "proof_page_indices",
            MappingProxyType(
                {
                    object_id: tuple(page_indices)
                    for object_id, page_indices in self.proof_page_indices.items()
                }
            ),
        )

    @classmethod
    def empty(cls) -> SynctexPageHints:
        return cls(MappingProxyType({}), MappingProxyType({}))


def _default_runner(
    *,
    args: Sequence[str],
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: float,
    termination_grace_seconds: float,
    max_output_bytes: int,
    cancellation_event: Event | None,
    workspace_limit_root: Path | None = None,
    max_workspace_bytes: int | None = None,
    max_workspace_files: int | None = None,
) -> SynctexProcessOutcome:
    outcome = _run_bounded_process(
        args=args,
        cwd=cwd,
        environment=environment,
        timeout_seconds=timeout_seconds,
        termination_grace_seconds=termination_grace_seconds,
        max_output_bytes=max_output_bytes,
        cancellation_event=cancellation_event,
        workspace_limit_root=workspace_limit_root,
        max_workspace_bytes=max_workspace_bytes,
        max_workspace_files=max_workspace_files,
    )
    return SynctexProcessOutcome(
        return_code=outcome.return_code,
        timed_out=outcome.timed_out,
        output=outcome.diagnostic,
        runtime_unavailable=outcome.runtime_unavailable,
        resource_limit=outcome.resource_limit,
        cancelled=outcome.cancelled,
    )


def _safe_environment(workspace: Path) -> dict[str, str]:
    return {
        "PATH": _SAFE_PATH,
        "HOME": str(workspace),
        "TMPDIR": str(workspace),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
        "SOURCE_DATE_EPOCH": "0",
        "openin_any": "p",
        "openout_any": "p",
    }


def _bounded_source_root(source_root: Path, limits: SynctexLimits) -> Path | None:
    try:
        if source_root.is_symlink():
            return None
        resolved = source_root.resolve(strict=True)
        if not resolved.is_dir():
            return None
        file_count = 0
        total_bytes = 0
        for raw_directory, directory_names, file_names in os.walk(
            resolved, topdown=True, followlinks=False
        ):
            directory = Path(raw_directory)
            directory_names.sort()
            file_names.sort()
            for name in (*directory_names, *file_names):
                candidate = directory / name
                if candidate.is_symlink():
                    return None
            for name in file_names:
                candidate = directory / name
                if not candidate.is_file():
                    return None
                file_count += 1
                total_bytes += candidate.stat().st_size
                if (
                    file_count > limits.max_source_files
                    or total_bytes > limits.max_source_bytes
                ):
                    return None
    except OSError:
        return None
    return resolved


def _safe_relative_path(raw_path: str | Path) -> Path | None:
    raw = str(raw_path)
    if not raw or "\x00" in raw or "\n" in raw or "\r" in raw or ":" in raw:
        return None
    candidate = Path(raw)
    if candidate.is_absolute() or any(part == ".." for part in candidate.parts):
        return None
    return candidate


def _query_lines(span: TexSourceSpan) -> tuple[int, ...]:
    midpoint = span.line_start + (span.line_end - span.line_start) // 2
    return tuple(sorted({span.line_start, midpoint, span.line_end}))


def _usable_process(outcome: SynctexProcessOutcome) -> bool:
    return (
        outcome.return_code == 0
        and not outcome.timed_out
        and not outcome.runtime_unavailable
        and outcome.resource_limit is None
        and not outcome.cancelled
    )


def _usable_compile(outcome: SynctexProcessOutcome) -> bool:
    return (
        outcome.return_code is not None
        and not outcome.timed_out
        and not outcome.runtime_unavailable
        and outcome.resource_limit is None
        and not outcome.cancelled
    )


def _bounded_artifact(path: Path, max_bytes: int) -> bool:
    try:
        return (
            not path.is_symlink()
            and path.is_file()
            and 0 < path.stat().st_size <= max_bytes
        )
    except OSError:
        return False


def _workspace_usage(root: Path) -> tuple[int, int] | None:
    file_count = 0
    total_bytes = 0
    try:
        for raw_directory, directory_names, file_names in os.walk(
            root,
            topdown=True,
            followlinks=False,
        ):
            directory_names.sort()
            file_names.sort()
            directory = Path(raw_directory)
            for name in file_names:
                file_count += 1
                total_bytes += (directory / name).stat(follow_symlinks=False).st_size
    except OSError:
        return None
    return file_count, total_bytes


def _parse_page_indices(output: str, limits: SynctexLimits) -> tuple[int, ...]:
    page_indices: set[int] = set()
    accepted_records = 0
    # The runner contract already caps captured bytes.  Keep the parser bounded
    # independently as well so a custom runner cannot hand it unbounded text.
    bounded_output = output[: limits.max_query_output_bytes]
    for match in _PAGE_RE.finditer(bounded_output):
        if accepted_records >= limits.max_records_per_query:
            break
        accepted_records += 1
        one_based_page = int(match.group(1))
        page_index = one_based_page - 1
        if 0 <= page_index <= MAX_COMPILED_PAGE_INDEX:
            page_indices.add(page_index)
    return tuple(sorted(page_indices))[:MAX_COMPILED_PAGE_HINTS]


def _freeze_page_mapping(
    values: Mapping[str, set[int]],
) -> Mapping[str, tuple[int, ...]]:
    return MappingProxyType(
        {
            object_id: tuple(sorted(page_indices))[:MAX_COMPILED_PAGE_HINTS]
            for object_id, page_indices in values.items()
            if page_indices
        }
    )


def _query_compiled_workspace(
    *,
    source_workspace: Path,
    selected_root: Path,
    pdf_path: Path,
    statement_queries: Sequence[SynctexSourceQuery],
    proof_queries: Sequence[SynctexSourceQuery],
    environment: Mapping[str, str],
    runner: SynctexProcessRunner,
    cancellation_event: Event | None,
    timeout_seconds: float,
    deadline: float,
    limits: SynctexLimits,
) -> SynctexPageHints:
    statement_pages: dict[str, set[int]] = {}
    proof_pages: dict[str, set[int]] = {}
    query_count = 0
    query_groups = (
        (statement_queries, statement_pages),
        (proof_queries, proof_pages),
    )
    for queries, pages_by_id in query_groups:
        for query in queries:
            if query_count >= limits.max_queries:
                return SynctexPageHints(
                    _freeze_page_mapping(statement_pages),
                    _freeze_page_mapping(proof_pages),
                )
            if cancellation_event is not None and cancellation_event.is_set():
                return SynctexPageHints.empty()
            source_relative = _safe_relative_path(query.span.source_file)
            if source_relative is None:
                continue
            source_path = source_workspace / source_relative
            try:
                cli_source = os.path.relpath(source_path, selected_root.parent)
            except ValueError:
                continue
            for line in _query_lines(query.span):
                if query_count >= limits.max_queries:
                    break
                if cancellation_event is not None and cancellation_event.is_set():
                    return SynctexPageHints.empty()
                remaining_seconds = deadline - time.monotonic()
                if remaining_seconds <= 0:
                    return SynctexPageHints.empty()
                query_count += 1
                outcome = runner(
                    args=(
                        "synctex",
                        "view",
                        "-i",
                        f"{line}:1:{cli_source}",
                        "-o",
                        pdf_path.name,
                    ),
                    cwd=pdf_path.parent,
                    environment=environment,
                    timeout_seconds=min(timeout_seconds, remaining_seconds),
                    termination_grace_seconds=limits.termination_grace_seconds,
                    max_output_bytes=limits.max_query_output_bytes,
                    cancellation_event=cancellation_event,
                )
                if outcome.cancelled:
                    return SynctexPageHints.empty()
                if not _usable_process(outcome):
                    if (
                        outcome.runtime_unavailable
                        or outcome.timed_out
                        or outcome.resource_limit is not None
                    ):
                        return SynctexPageHints.empty()
                    continue
                page_indices = _parse_page_indices(outcome.output, limits)
                if page_indices:
                    pages_by_id.setdefault(query.object_id, set()).update(page_indices)
    return SynctexPageHints(
        _freeze_page_mapping(statement_pages),
        _freeze_page_mapping(proof_pages),
    )


def query_synctex_page_hints(
    *,
    source_root: Path,
    selected_root: str | Path,
    statement_queries: Sequence[SynctexSourceQuery] = (),
    proof_queries: Sequence[SynctexSourceQuery] = (),
    runner: SynctexProcessRunner | None = None,
    cancellation_event: Event | None = None,
    timeout_seconds: float = 20.0,
    limits: SynctexLimits | None = None,
) -> SynctexPageHints:
    """Compile and query the selected root in a private, bounded workspace.

    ``selected_root`` and every source filename are relative to ``source_root``.
    Expected compilation, CLI, artifact, cancellation, and filesystem failures
    return empty hints so the caller can retain its monotonic matching behavior.
    """

    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("SyncTeX timeout must be finite and positive")
    selected_limits = limits or SynctexLimits()
    if not statement_queries and not proof_queries:
        return SynctexPageHints.empty()
    if cancellation_event is not None and cancellation_event.is_set():
        return SynctexPageHints.empty()
    deadline = time.monotonic() + timeout_seconds
    bounded_statement_queries = tuple(statement_queries[: selected_limits.max_objects])
    remaining_objects = selected_limits.max_objects - len(bounded_statement_queries)
    bounded_proof_queries = tuple(proof_queries[:remaining_objects])
    selected_relative = _safe_relative_path(selected_root)
    resolved_source_root = _bounded_source_root(source_root, selected_limits)
    if selected_relative is None or resolved_source_root is None:
        return SynctexPageHints.empty()
    if not (resolved_source_root / selected_relative).is_file():
        return SynctexPageHints.empty()

    try:
        with tempfile.TemporaryDirectory(prefix="math_reader_synctex_") as raw_tmp:
            workspace = Path(raw_tmp).resolve()
            source_workspace = workspace / "source"
            shutil.copytree(resolved_source_root, source_workspace)
            baseline_usage = _workspace_usage(source_workspace)
            if baseline_usage is None:
                return SynctexPageHints.empty()
            baseline_file_count, baseline_bytes = baseline_usage
            selected_runner = runner or partial(
                _default_runner,
                workspace_limit_root=source_workspace,
                max_workspace_bytes=(
                    baseline_bytes + selected_limits.max_generated_workspace_bytes
                ),
                max_workspace_files=(
                    baseline_file_count + selected_limits.max_generated_workspace_files
                ),
            )
            target = source_workspace / selected_relative
            pdf_path = target.with_suffix(".pdf")
            synctex_gz_path = target.with_suffix(".synctex.gz")
            synctex_path = target.with_suffix(".synctex")
            environment = _safe_environment(workspace)
            for engine in _ENGINES:
                if cancellation_event is not None and cancellation_event.is_set():
                    return SynctexPageHints.empty()
                for artifact in (pdf_path, synctex_gz_path, synctex_path):
                    artifact.unlink(missing_ok=True)
                remaining_seconds = deadline - time.monotonic()
                if remaining_seconds <= 0:
                    return SynctexPageHints.empty()
                outcome = selected_runner(
                    args=(
                        engine,
                        "-interaction=nonstopmode",
                        "-file-line-error",
                        "-synctex=1",
                        "-no-shell-escape",
                        target.name,
                    ),
                    cwd=target.parent,
                    environment=environment,
                    timeout_seconds=min(timeout_seconds, remaining_seconds),
                    termination_grace_seconds=(
                        selected_limits.termination_grace_seconds
                    ),
                    max_output_bytes=selected_limits.max_compile_output_bytes,
                    cancellation_event=cancellation_event,
                )
                if outcome.cancelled:
                    return SynctexPageHints.empty()
                # SyncTeX itself prefers the compressed sibling when both are
                # present, so an oversized compressed artifact must not be
                # bypassed in favor of a smaller plain artifact.
                produced_synctex = (
                    synctex_gz_path if synctex_gz_path.exists() else synctex_path
                )
                usable_artifacts = _bounded_artifact(
                    pdf_path, selected_limits.max_pdf_bytes
                ) and _bounded_artifact(
                    produced_synctex, selected_limits.max_synctex_bytes
                )
                if not _usable_compile(outcome) or not usable_artifacts:
                    continue
                return _query_compiled_workspace(
                    source_workspace=source_workspace,
                    selected_root=target,
                    pdf_path=pdf_path,
                    statement_queries=bounded_statement_queries,
                    proof_queries=bounded_proof_queries,
                    environment=environment,
                    runner=selected_runner,
                    cancellation_event=cancellation_event,
                    timeout_seconds=timeout_seconds,
                    deadline=deadline,
                    limits=selected_limits,
                )
    except OSError:
        return SynctexPageHints.empty()
    return SynctexPageHints.empty()


__all__ = [
    "MAX_COMPILED_PAGE_HINTS",
    "MAX_COMPILED_PAGE_INDEX",
    "SynctexLimits",
    "SynctexPageHints",
    "SynctexProcessOutcome",
    "SynctexProcessRunner",
    "SynctexSourceQuery",
    "query_synctex_page_hints",
]
