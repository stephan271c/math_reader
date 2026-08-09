"""Historical-compatible AUX orchestration for trusted TeX source trees.

arXiv source is trusted-but-fallible enrichment input, not hostile untrusted
code.  A private temporary workspace, symlink checks, ``-no-shell-escape``, a
scrubbed environment, subprocess timeout and process-group cleanup, archive
limits, and AUX output limits are pragmatic safeguards, not a sandbox.

The shared profile ranks at most three candidate roots and tries ``pdflatex``
then ``lualatex`` exactly once per root.  All attempts share one private source
copy and each completed process is followed by a bounded AUX parse.  Expected
launch, runtime, timeout, resource, exit, and parse failures belong to this
attempt loop and do not prevent a later engine/root from succeeding.  The modern
runner safety extensions can intentionally differ from the old research
subprocess for arbitrary TeX, so parity is claimed only for the supported
trusted-arXiv profile.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import subprocess
import tempfile
from threading import Event
import time
from typing import Protocol

from doc_processing.latex_utils.references.normalization import (
    SourceLabelKey,
    normalize_source_label_key,
)

from .contracts import TexCompilationArtifacts
from .source_file_policy import is_generated_tex_source, root_filename_score
from .source_graph import reconcile_recorder_input_runs


TRUSTED_ARXIV_LOCAL_PROFILE = "trusted_arxiv_local_profile"
HISTORICAL_AUX_COMPILATION_PROFILE = "historical-aux-v1"
_SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"
_HISTORICAL_ENGINES = ("pdflatex", "lualatex")
_MAX_COMPILE_TARGETS = 3
_MAX_TEX_FILE_BYTES = 64 * 1024 * 1024
_SYSTEM_TEX_PATH_MARKERS = frozenset(
    {"texlive", "texmf", "texmf-dist", "texmf-local", "texmf-var"}
)
_AUX_DIRECTIVE_RE = re.compile(
    r"^[ \t]*\\(newlabel|bibcite)(?![A-Za-z@])",
    re.MULTILINE,
)


@dataclass(frozen=True, slots=True)
class AuxCompilationLimits:
    """Direct output limits for one temporary AUX compilation."""

    max_process_output_bytes: int = 256 * 1024
    max_tex_candidates: int = 10_000
    max_tex_total_bytes: int = 128 * 1024 * 1024
    max_diagnostic_chars: int = 2_000
    max_aux_files: int = 64
    max_aux_file_bytes: int = 2 * 1024 * 1024
    max_aux_total_bytes: int = 8 * 1024 * 1024
    max_aux_path_depth: int = 12
    max_recovered_mappings: int = 20_000
    max_recorder_file_bytes: int = 4 * 1024 * 1024
    max_recorder_events: int = 50_000
    max_recorder_line_bytes: int = 4_096
    max_recorder_path_length: int = 1_024
    max_recorder_path_depth: int = 32
    max_synctex_file_bytes: int = 16 * 1024 * 1024
    termination_grace_seconds: float = 1.0

    def __post_init__(self) -> None:
        integer_limits = (
            self.max_process_output_bytes,
            self.max_tex_candidates,
            self.max_tex_total_bytes,
            self.max_aux_files,
            self.max_aux_file_bytes,
            self.max_aux_total_bytes,
            self.max_aux_path_depth,
            self.max_recovered_mappings,
            self.max_recorder_file_bytes,
            self.max_recorder_events,
            self.max_recorder_line_bytes,
            self.max_recorder_path_length,
            self.max_recorder_path_depth,
            self.max_synctex_file_bytes,
        )
        if any(value <= 0 for value in integer_limits):
            raise ValueError("AUX compilation limits must be positive")
        if self.max_diagnostic_chars < 0 or self.termination_grace_seconds < 0:
            raise ValueError("AUX diagnostic and termination limits are invalid")


@dataclass(frozen=True, slots=True)
class AuxProcessOutcome:
    """Outcome of one compiler pass."""

    return_code: int | None
    timed_out: bool
    diagnostic: str = ""
    runtime_unavailable: bool = False
    resource_limit: str | None = None
    cancelled: bool = False


class AuxProcessRunner(Protocol):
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
    ) -> AuxProcessOutcome: ...


class AuxOutputError(ValueError):
    """AUX output was malformed or exceeded a parser limit."""


@dataclass(frozen=True, slots=True)
class _AuxLabelDefinition:
    source_label: SourceLabelKey
    display_number: str
    aux_file: str


@dataclass(frozen=True, slots=True)
class _RecorderTrace:
    inputs: tuple[str, ...] = ()
    unusable: bool = False


def _validate_source_tree(source_root: Path) -> Path:
    if source_root.is_symlink():
        raise ValueError("AUX source root must not be a symbolic link")
    resolved_root = source_root.resolve()
    if not resolved_root.is_dir():
        raise ValueError("AUX source root is not a directory")
    for raw_directory, directory_names, file_names in os.walk(
        resolved_root,
        topdown=True,
        followlinks=False,
    ):
        directory = Path(raw_directory)
        for name in (*directory_names, *file_names):
            if (directory / name).is_symlink():
                raise ValueError("AUX source tree contains a symbolic link")
    return resolved_root


def _rank_compile_targets(
    source_root: Path, limits: AuxCompilationLimits
) -> tuple[Path, ...]:
    """Return the first three roots in the historical deterministic order."""

    ranked: list[tuple[int, int, str, Path]] = []
    candidate_count = 0
    total_bytes = 0
    for candidate in source_root.rglob("*.tex"):
        candidate_count += 1
        if candidate_count > limits.max_tex_candidates:
            raise AuxOutputError("TeX candidates exceed the file-count limit")
        relative = candidate.relative_to(source_root)
        if is_generated_tex_source(relative):
            continue
        try:
            if candidate.is_symlink() or not candidate.is_file():
                continue
            resolved = candidate.resolve()
            size = candidate.stat().st_size
            if not resolved.is_relative_to(source_root) or size > _MAX_TEX_FILE_BYTES:
                continue
            total_bytes += size
            if total_bytes > limits.max_tex_total_bytes:
                raise AuxOutputError("TeX candidates exceed the total-byte limit")
            text = candidate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        score = 10 if re.search(r"\\documentclass", text) else 0
        score += root_filename_score(candidate)
        relative_text = relative.as_posix()
        ranked.append((-score, len(relative.parts), relative_text, relative))
    ranked.sort(key=lambda item: item[:3])
    return tuple(item[3] for item in ranked[:_MAX_COMPILE_TARGETS])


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


def _process_group_exists(process_group_id: int) -> bool:
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _terminate_process_group(
    process: subprocess.Popen[bytes],
    process_group_id: int,
    *,
    grace_seconds: float,
    deadline: float,
) -> None:
    """Terminate descendants even when the process-group leader exited first."""

    if _process_group_exists(process_group_id):
        try:
            os.killpg(process_group_id, signal.SIGTERM)
        except ProcessLookupError:
            pass
    grace_deadline = min(deadline, time.monotonic() + grace_seconds)
    while _process_group_exists(process_group_id) and time.monotonic() < grace_deadline:
        if process.poll() is None:
            try:
                process.wait(
                    timeout=min(0.02, max(0.0, grace_deadline - time.monotonic()))
                )
            except subprocess.TimeoutExpired:
                pass
        time.sleep(0.01)
    if _process_group_exists(process_group_id):
        try:
            os.killpg(process_group_id, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            process.poll()
            return
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            process.poll()


def _diagnostic_text(payload: bytes, *, truncated: bool) -> str:
    text = payload.decode("utf-8", errors="replace")
    return f"{text}\n[output truncated]" if truncated else text


def _drain_process_output(
    output_fd: int,
    captured: bytearray,
    max_output_bytes: int,
) -> tuple[bool, bool]:
    """Drain available pipe bytes, retaining no more than the configured prefix."""

    saw_eof = False
    output_limited = False
    while True:
        try:
            chunk = os.read(output_fd, 64 * 1024)
        except BlockingIOError:
            break
        if not chunk:
            saw_eof = True
            break
        remaining_capacity = max_output_bytes - len(captured)
        if remaining_capacity > 0:
            captured.extend(chunk[:remaining_capacity])
        if len(chunk) > remaining_capacity:
            output_limited = True
            break
    return saw_eof, output_limited


def _default_runner(
    *,
    args: Sequence[str],
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: float,
    termination_grace_seconds: float,
    max_output_bytes: int,
    cancellation_event: Event | None = None,
    workspace_limit_root: Path | None = None,
    max_workspace_bytes: int | None = None,
    max_workspace_files: int | None = None,
) -> AuxProcessOutcome:
    """Run one pass without thread-unsafe ``preexec_fn`` hooks."""

    deadline = time.monotonic() + timeout_seconds
    try:
        process = subprocess.Popen(
            list(args),
            cwd=cwd,
            env=dict(environment),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except FileNotFoundError:
        return AuxProcessOutcome(
            return_code=None,
            timed_out=False,
            runtime_unavailable=True,
            diagnostic="configured compiler executable was not found",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return AuxProcessOutcome(
            return_code=None,
            timed_out=False,
            diagnostic=f"compiler launch failed: {exc.__class__.__name__}",
        )

    process_group_id = process.pid
    stdout = process.stdout
    selector: selectors.BaseSelector | None = None
    output_fd: int | None = None
    captured = bytearray()
    timed_out = False
    output_limited = False
    workspace_limit: str | None = None
    cancelled = False
    return_code: int | None = None
    next_workspace_check = 0.0

    def workspace_limit_exceeded() -> str | None:
        if workspace_limit_root is None:
            return None
        file_count = 0
        total_bytes = 0
        try:
            for raw_directory, directory_names, file_names in os.walk(
                workspace_limit_root,
                topdown=True,
                followlinks=False,
            ):
                directory_names.sort()
                file_names.sort()
                directory = Path(raw_directory)
                for name in file_names:
                    file_count += 1
                    if (
                        max_workspace_files is not None
                        and file_count > max_workspace_files
                    ):
                        return "workspace_files"
                    total_bytes += (
                        (directory / name).stat(follow_symlinks=False).st_size
                    )
                    if (
                        max_workspace_bytes is not None
                        and total_bytes > max_workspace_bytes
                    ):
                        return "workspace_bytes"
        except OSError:
            return "workspace_scan"
        return None

    try:
        if stdout is None:
            raise RuntimeError("compiler output pipe was not created")
        output_fd = stdout.fileno()
        os.set_blocking(output_fd, False)
        selector = selectors.DefaultSelector()
        selector.register(output_fd, selectors.EVENT_READ)
        while True:
            now = time.monotonic()
            if workspace_limit_root is not None and now >= next_workspace_check:
                workspace_limit = workspace_limit_exceeded()
                next_workspace_check = now + 0.05
                if workspace_limit is not None:
                    break
            if cancellation_event is not None and cancellation_event.is_set():
                cancelled = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            selector.select(timeout=min(0.02, remaining))
            pipe_eof, reached_limit = _drain_process_output(
                output_fd, captured, max_output_bytes
            )
            output_limited |= reached_limit
            if output_limited:
                break
            return_code = process.poll()
            if return_code is not None:
                _, reached_limit = _drain_process_output(
                    output_fd, captured, max_output_bytes
                )
                output_limited |= reached_limit
                break
            if pipe_eof:
                return_code = process.poll()
                if return_code is not None:
                    break
    finally:
        if selector is not None:
            with suppress(Exception):
                selector.close()
        try:
            _terminate_process_group(
                process,
                process_group_id,
                grace_seconds=termination_grace_seconds,
                deadline=deadline,
            )
        finally:
            if output_fd is not None:
                with suppress(OSError):
                    _, reached_limit = _drain_process_output(
                        output_fd, captured, max_output_bytes
                    )
                    output_limited |= reached_limit
            if stdout is not None:
                with suppress(OSError):
                    stdout.close()
    if time.monotonic() >= deadline and return_code is None and not cancelled:
        timed_out = True
    if workspace_limit is None:
        workspace_limit = workspace_limit_exceeded()
    return AuxProcessOutcome(
        return_code=return_code,
        timed_out=timed_out,
        cancelled=cancelled,
        diagnostic=_diagnostic_text(bytes(captured), truncated=output_limited),
        resource_limit=(
            workspace_limit
            if workspace_limit is not None
            else "diagnostic_output_bytes"
            if output_limited
            else None
        ),
    )


def _bounded_aux_paths(
    workspace: Path,
    limits: AuxCompilationLimits,
) -> Iterator[Path]:
    resolved_workspace = workspace.resolve()
    file_count = 0
    total_bytes = 0
    for raw_directory, directory_names, file_names in os.walk(
        workspace,
        topdown=True,
        followlinks=False,
    ):
        directory = Path(raw_directory)
        directory_names.sort()
        file_names.sort()
        for name in directory_names:
            if (directory / name).is_symlink():
                raise AuxOutputError("AUX output contains a symbolic-link directory")
        for name in file_names:
            if not name.casefold().endswith(".aux"):
                continue
            aux_file = directory / name
            relative = aux_file.relative_to(workspace)
            if len(relative.parts) > limits.max_aux_path_depth:
                raise AuxOutputError("AUX output exceeds the path-depth limit")
            if aux_file.is_symlink():
                raise AuxOutputError("AUX output contains a symbolic link")
            resolved = aux_file.resolve()
            if not resolved.is_relative_to(resolved_workspace):
                raise AuxOutputError("AUX output escaped the private workspace")
            size = aux_file.stat().st_size
            file_count += 1
            total_bytes += size
            if file_count > limits.max_aux_files:
                raise AuxOutputError("AUX output exceeds the file-count limit")
            if size > limits.max_aux_file_bytes:
                raise AuxOutputError("AUX output exceeds the per-file byte limit")
            if total_bytes > limits.max_aux_total_bytes:
                raise AuxOutputError("AUX output exceeds the total-byte limit")
            yield aux_file


def _read_brace_group(text: str, start: int) -> tuple[str, int]:
    """Read one balanced TeX group without interpreting its nested contents."""

    if start >= len(text) or text[start] != "{":
        raise AuxOutputError("AUX output contains a malformed mapping directive")
    depth = 1
    cursor = start + 1
    while cursor < len(text):
        char = text[cursor]
        if char == "\\" and cursor + 1 < len(text):
            cursor += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : cursor], cursor + 1
        cursor += 1
    raise AuxOutputError("AUX output contains a malformed mapping directive")


def _skip_whitespace(text: str, cursor: int) -> int:
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    return cursor


def _parse_mapping_directives(text: str) -> Iterator[tuple[str, str, str]]:
    """Yield directive kind, key, and leading value from balanced AUX groups."""

    for directive in _AUX_DIRECTIVE_RE.finditer(text):
        kind = directive.group(1)
        cursor = _skip_whitespace(text, directive.end())
        key, cursor = _read_brace_group(text, cursor)
        cursor = _skip_whitespace(text, cursor)
        payload, _ = _read_brace_group(text, cursor)
        leading = payload.strip()
        if leading.startswith("{"):
            leading, _ = _read_brace_group(leading, 0)
        elif kind == "newlabel":
            raise AuxOutputError("AUX output contains a malformed mapping directive")
        yield kind, key, leading


def _parse_aux_files(
    workspace: Path,
    limits: AuxCompilationLimits,
) -> tuple[dict[SourceLabelKey, str], dict[str, str]]:
    labels, bibliography, _, _ = _parse_aux_files_with_definitions(workspace, limits)
    return labels, bibliography


def _parse_aux_files_with_definitions(
    workspace: Path,
    limits: AuxCompilationLimits,
    *,
    included_paths: frozenset[str] | None = None,
) -> tuple[
    dict[SourceLabelKey, str],
    dict[str, str],
    dict[SourceLabelKey, tuple[_AuxLabelDefinition, ...]],
    bool,
]:
    label_values: dict[SourceLabelKey, set[str]] = {}
    bibliography_values: dict[str, set[str]] = {}
    definitions: dict[SourceLabelKey, list[_AuxLabelDefinition]] = {}

    def check_mapping_limit() -> None:
        if len(label_values) + len(bibliography_values) > limits.max_recovered_mappings:
            raise AuxOutputError("AUX output exceeds the mapping-count limit")

    for aux_file in _bounded_aux_paths(workspace, limits):
        relative = aux_file.relative_to(workspace).as_posix()
        if included_paths is not None and relative not in included_paths:
            continue
        with aux_file.open("rb") as handle:
            payload = handle.read(limits.max_aux_file_bytes + 1)
        if len(payload) > limits.max_aux_file_bytes:
            raise AuxOutputError("AUX output exceeds the per-file byte limit")
        text = payload.decode("utf-8", errors="replace")
        for kind, raw_key, raw_value in _parse_mapping_directives(text):
            key = raw_key if kind == "newlabel" else raw_key.strip()
            value = raw_value.strip()
            if len(key) > 256 or len(value) > 128:
                raise AuxOutputError("AUX output contains an oversized mapping")
            if not key:
                raise AuxOutputError("AUX output contains an invalid mapping")
            if kind == "newlabel":
                label = normalize_source_label_key(key)
                if label is None:
                    raise AuxOutputError("AUX output contains an invalid label mapping")
                if not value:
                    continue
                definitions.setdefault(label, []).append(
                    _AuxLabelDefinition(label, value, relative)
                )
                if label not in label_values:
                    label_values[label] = set()
                    check_mapping_limit()
                label_values[label].add(value)
            elif not value:
                raise AuxOutputError("AUX output contains an invalid mapping")
            else:
                if key not in bibliography_values:
                    bibliography_values[key] = set()
                    check_mapping_limit()
                bibliography_values[key].add(value)
    labels = {
        label: next(iter(values))
        for label, values in label_values.items()
        if len(values) == 1
    }
    bibliography = {
        key: next(iter(values))
        for key, values in bibliography_values.items()
        if len(values) == 1
    }
    ambiguous = any(len(values) > 1 for values in label_values.values()) or any(
        len(values) > 1 for values in bibliography_values.values()
    )
    return (
        labels,
        bibliography,
        {label: tuple(rows) for label, rows in definitions.items()},
        ambiguous,
    )


def _aux_file_fingerprints(
    workspace: Path, limits: AuxCompilationLimits
) -> dict[str, tuple[int, int, str]]:
    fingerprints: dict[str, tuple[int, int, str]] = {}
    for aux_file in _bounded_aux_paths(workspace, limits):
        payload = aux_file.read_bytes()
        stat = aux_file.stat()
        fingerprints[aux_file.relative_to(workspace).as_posix()] = (
            stat.st_mtime_ns,
            stat.st_size,
            hashlib.sha256(payload).hexdigest(),
        )
    return fingerprints


def _source_input_snapshot(source_workspace: Path) -> frozenset[str]:
    structural_suffixes = {".tex", ".ltx", ".sty", ".cls"}
    return frozenset(
        path.relative_to(source_workspace).as_posix()
        for path in source_workspace.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and (path.suffix.casefold() in structural_suffixes or not path.suffix)
    )


def _recorder_evidence(
    recorder_path: Path,
    *,
    source_workspace: Path,
    cwd: Path,
    source_snapshot: frozenset[str],
    compile_target: str,
    limits: AuxCompilationLimits,
) -> _RecorderTrace:
    structural_suffixes = {".tex", ".ltx", ".sty", ".cls"}
    if not recorder_path.exists():
        return _RecorderTrace(unusable=True)
    try:
        if recorder_path.is_symlink() or not recorder_path.is_file():
            raise AuxOutputError("recorder output is not a regular file")
        size = recorder_path.stat().st_size
        if size > limits.max_recorder_file_bytes:
            return _RecorderTrace(unusable=True)
        payload = recorder_path.read_bytes()
    except OSError as exc:
        raise AuxOutputError("recorder output could not be read") from exc
    if payload and not payload.endswith((b"\n", b"\r")):
        raise AuxOutputError("recorder output is truncated")
    try:
        text = payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise AuxOutputError("recorder output is malformed") from exc

    resolved_workspace = source_workspace.resolve()
    resolved_cwd = cwd.resolve()
    recorder_pwd = resolved_cwd
    input_runs: list[str] = []
    event_count = 0
    for raw_line in text.splitlines():
        line_bytes = raw_line.encode("utf-8")
        if len(line_bytes) > limits.max_recorder_line_bytes:
            return _RecorderTrace(unusable=True)
        if any(ord(character) < 32 and character != "\t" for character in raw_line):
            raise AuxOutputError("recorder output contains control characters")
        if raw_line.startswith("PWD "):
            raw_pwd = raw_line[4:].strip()
            if not raw_pwd or len(raw_pwd) > limits.max_recorder_path_length:
                raise AuxOutputError("recorder PWD is malformed")
            pwd_path = Path(raw_pwd)
            if not pwd_path.is_absolute() or ".." in pwd_path.parts:
                raise AuxOutputError("recorder PWD is unsafe")
            recorder_pwd = pwd_path.resolve()
            if recorder_pwd != resolved_cwd:
                raise AuxOutputError("recorder PWD disagrees with the compiler attempt")
            continue
        if not raw_line.startswith("INPUT"):
            continue
        if not raw_line.startswith("INPUT "):
            raise AuxOutputError("recorder input event is malformed")
        event_count += 1
        if event_count > limits.max_recorder_events:
            return _RecorderTrace(unusable=True)
        raw_path = raw_line[6:].strip()
        if len(raw_path) > limits.max_recorder_path_length:
            return _RecorderTrace(unusable=True)
        if not raw_path or "\x00" in raw_path:
            raise AuxOutputError("recorder input path is malformed")
        input_path = Path(raw_path)
        if ".." in input_path.parts:
            raise AuxOutputError("recorder input path contains traversal")
        candidate = (
            input_path if input_path.is_absolute() else recorder_pwd / input_path
        )
        try:
            resolved = candidate.resolve()
        except OSError as exc:
            raise AuxOutputError("recorder input path could not be resolved") from exc
        if not resolved.is_relative_to(resolved_workspace):
            if (
                resolved.suffix
                and resolved.suffix.casefold() not in structural_suffixes
            ):
                continue
            if any(
                part.casefold() in _SYSTEM_TEX_PATH_MARKERS for part in resolved.parts
            ):
                continue
            raise AuxOutputError("recorder input escaped the copied source workspace")
        relative = resolved.relative_to(resolved_workspace)
        # TeX records every input it opens, including generated ``.aux``/``.toc``
        # files and local binary assets.  Those are neither source-graph nodes nor
        # evidence that a new source file appeared during compilation, so discard
        # them before enforcing the immutable source snapshot below.
        if len(relative.parts) > limits.max_recorder_path_depth:
            return _RecorderTrace(unusable=True)
        if relative.suffix and relative.suffix.casefold() not in structural_suffixes:
            continue
        relative_text = relative.as_posix()
        if relative_text not in source_snapshot:
            raise AuxOutputError("recorder input was not present in the copied source")
        archive_path = source_workspace / relative
        if archive_path.is_symlink() or not archive_path.is_file():
            raise AuxOutputError("recorder input is not a regular archive file")
        if not input_runs or input_runs[-1] != relative_text:
            input_runs.append(relative_text)
    inputs = reconcile_recorder_input_runs(
        source_workspace,
        compile_target,
        tuple(input_runs),
    )
    if not inputs or compile_target not in inputs:
        raise AuxOutputError("recorder output contains no usable root-bound trace")
    return _RecorderTrace(inputs=tuple(inputs))


def compile_aux(
    source_root: Path,
    *,
    timeout_seconds: float = 45.0,
    limits: AuxCompilationLimits | None = None,
    runner: AuxProcessRunner | None = None,
    cancellation_event: Event | None = None,
) -> TexCompilationArtifacts:
    """Recover bounded AUX mappings and one usable compiler-observed source trace."""

    selected_limits = limits or AuxCompilationLimits()
    selected_runner = runner or _default_runner
    warning_codes: list[str] = []

    def warn(code: str) -> None:
        if code not in warning_codes:
            warning_codes.append(code)

    def result(
        *,
        labels: Mapping[SourceLabelKey, str] | None = None,
        bibliography: Mapping[str, str] | None = None,
        traced_root: str | None = None,
        traced_inputs: tuple[str, ...] = (),
    ) -> TexCompilationArtifacts:
        if traced_root is None:
            warn("latex_static_graph_fallback")
        return TexCompilationArtifacts(
            label_to_display_number=labels or {},
            bibliography_key_to_marker=bibliography or {},
            traced_root=traced_root,
            traced_inputs=traced_inputs,
            warning_codes=tuple(warning_codes),
        )

    if cancellation_event is not None and cancellation_event.is_set():
        warn("latex_compile_failed")
        return result()
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        warn("latex_compile_failed")
        return result()
    try:
        resolved_root = _validate_source_tree(source_root)
    except ValueError:
        warn("latex_compile_failed")
        return result()
    try:
        targets = _rank_compile_targets(resolved_root, selected_limits)
    except AuxOutputError:
        warn("latex_compile_failed")
        return result()
    if not targets:
        return result()

    unavailable_engines: set[str] = set()
    best_labels: Mapping[SourceLabelKey, str] = {}
    best_bibliography: Mapping[str, str] = {}

    with tempfile.TemporaryDirectory(prefix="math_reader_aux_") as raw_tmp:
        workspace = Path(raw_tmp).resolve()
        source_workspace = workspace / "source"
        # Historical source-supplied AUX and later generated files are retained,
        # but every parse remains subject to the same explicit AUX bounds.
        shutil.copytree(resolved_root, source_workspace)
        source_snapshot = _source_input_snapshot(source_workspace)
        environment = _safe_environment(workspace)
        try:
            previous_fingerprints = _aux_file_fingerprints(
                source_workspace, selected_limits
            )
        except (OSError, AuxOutputError):
            previous_fingerprints = {}
            warn("latex_compile_failed")
        retained_aux_paths = frozenset(previous_fingerprints)
        for relative_target in targets:
            target = source_workspace / relative_target
            for engine in _HISTORICAL_ENGINES:
                if cancellation_event is not None and cancellation_event.is_set():
                    warn("latex_compile_failed")
                    return result(
                        labels=best_labels,
                        bibliography=best_bibliography,
                    )
                if engine in unavailable_engines:
                    continue

                recorder_path = target.with_suffix(".fls")
                synctex_path = target.with_suffix(".synctex.gz")
                trace_cleanup_failed = False
                for attempt_output in (recorder_path, synctex_path):
                    try:
                        attempt_output.unlink(missing_ok=True)
                    except OSError:
                        trace_cleanup_failed = True
                        warn("latex_trace_unusable")
                outcome = selected_runner(
                    args=(
                        engine,
                        "-interaction=nonstopmode",
                        "-file-line-error",
                        "-draftmode",
                        "-recorder",
                        "-synctex=1",
                        "-no-shell-escape",
                        target.name,
                    ),
                    cwd=target.parent,
                    environment=environment,
                    timeout_seconds=timeout_seconds,
                    termination_grace_seconds=(
                        selected_limits.termination_grace_seconds
                    ),
                    max_output_bytes=selected_limits.max_process_output_bytes,
                    cancellation_event=cancellation_event,
                )

                try:
                    current_fingerprints = _aux_file_fingerprints(
                        source_workspace, selected_limits
                    )
                except (OSError, AuxOutputError):
                    current_fingerprints = previous_fingerprints
                    warn("latex_compile_failed")
                changed_aux_files = {
                    relative
                    for relative, fingerprint in current_fingerprints.items()
                    if previous_fingerprints.get(relative) != fingerprint
                }
                previous_fingerprints = current_fingerprints

                if outcome.cancelled:
                    warn("latex_compile_failed")
                    return result(
                        labels=best_labels,
                        bibliography=best_bibliography,
                    )
                if outcome.runtime_unavailable:
                    unavailable_engines.add(engine)
                    warn("latex_compile_unavailable")
                    continue
                if outcome.timed_out:
                    warn("latex_compile_timed_out")
                    continue
                if outcome.resource_limit is not None:
                    warn("latex_compile_failed")
                    continue
                if outcome.return_code is None:
                    warn("latex_compile_failed")
                    continue

                if outcome.return_code != 0:
                    warn("latex_compile_failed")
                successful = outcome.return_code == 0
                recorder = _RecorderTrace()
                if successful:
                    if trace_cleanup_failed:
                        recorder = _RecorderTrace(unusable=True)
                    else:
                        try:
                            recorder = _recorder_evidence(
                                recorder_path,
                                source_workspace=source_workspace,
                                cwd=target.parent,
                                source_snapshot=source_snapshot,
                                compile_target=relative_target.as_posix(),
                                limits=selected_limits,
                            )
                        except AuxOutputError:
                            recorder = _RecorderTrace(unusable=True)
                    if recorder.unusable:
                        warn("latex_trace_unusable")
                try:
                    labels, bibliography, _definitions, ambiguous = (
                        _parse_aux_files_with_definitions(
                            source_workspace,
                            selected_limits,
                            included_paths=frozenset(changed_aux_files),
                        )
                    )
                except (OSError, AuxOutputError):
                    warn("latex_compile_failed")
                    if successful and recorder.inputs:
                        return result(
                            traced_root=relative_target.as_posix(),
                            traced_inputs=recorder.inputs,
                        )
                    continue
                if ambiguous:
                    warn("latex_mapping_ambiguous")
                if successful and recorder.inputs:
                    return result(
                        labels=labels,
                        bibliography=bibliography,
                        traced_root=relative_target.as_posix(),
                        traced_inputs=recorder.inputs,
                    )
                if (
                    (labels or bibliography)
                    and not best_labels
                    and not best_bibliography
                ):
                    best_labels = labels
                    best_bibliography = bibliography

        if best_labels or best_bibliography:
            return result(
                labels=best_labels,
                bibliography=best_bibliography,
            )

        # The historical implementation performed one last parse after all
        # process attempts. This can recover bounded source-supplied AUX facts
        # without inventing a successful engine.
        try:
            labels, bibliography, _definitions, ambiguous = (
                _parse_aux_files_with_definitions(
                    source_workspace,
                    selected_limits,
                    included_paths=retained_aux_paths,
                )
            )
        except (OSError, AuxOutputError):
            warn("latex_compile_failed")
            return result()
        if ambiguous:
            warn("latex_mapping_ambiguous")
        if labels or bibliography:
            return result(
                labels=labels,
                bibliography=bibliography,
            )
        if not warning_codes:
            warn("latex_compile_failed")
        return result()


__all__ = [
    "AuxCompilationLimits",
    "AuxOutputError",
    "AuxProcessOutcome",
    "AuxProcessRunner",
    "HISTORICAL_AUX_COMPILATION_PROFILE",
    "TRUSTED_ARXIV_LOCAL_PROFILE",
    "compile_aux",
]
