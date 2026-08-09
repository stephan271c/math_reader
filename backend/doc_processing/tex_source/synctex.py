"""Bounded SyncTeX values and helpers for the private compiler session."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from threading import Event
from types import MappingProxyType
from typing import Protocol

from .aux_compiler import _default_runner as _run_bounded_process
from .contracts import (
    MAX_COMPILED_PAGE_HINTS,
    MAX_COMPILED_PAGE_INDEX,
    TexSourceSpan,
)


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
    """Compatibility wrapper around the one retained compiler-session lifecycle."""

    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("SyncTeX timeout must be finite and positive")
    selected_limits = limits or SynctexLimits()
    if not statement_queries and not proof_queries:
        return SynctexPageHints.empty()
    # Imported lazily to avoid a module cycle: the session consumes the bounded
    # SyncTeX value types and parsing helpers above.
    from .compiler_session import open_tex_compiler_session

    with open_tex_compiler_session(
        source_root,
        timeout_seconds=timeout_seconds,
        cancellation_event=cancellation_event,
        synctex_limits=selected_limits,
        runner=runner,
    ) as session:
        return session.query_page_hints(
            selected_root=str(selected_root),
            statement_queries=statement_queries,
            proof_queries=proof_queries,
        )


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
