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

from .contracts import (
    AuxCompilationResult,
    AuxLabelMappingEvidence,
    AuxMappingOrigin,
    AuxStatus,
    DiagnosticSeverity,
    TexSourceDiagnostic,
)
from .source_file_policy import is_generated_tex_source


TRUSTED_ARXIV_LOCAL_PROFILE = "trusted_arxiv_local_profile"
HISTORICAL_AUX_COMPILATION_PROFILE = "historical-aux-v1"
_RUNNER_POLICY_VERSION = "trusted-arxiv-local-v4"
_AUX_PARSER_VERSION = "aux-parser-v4"
_SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"
_HISTORICAL_ENGINES = ("pdflatex", "lualatex")
_MAX_COMPILE_TARGETS = 3
_MAX_TEX_FILE_BYTES = 64 * 1024 * 1024
_MAX_RESULT_DIAGNOSTICS = 24
_MAX_DIAGNOSTIC_TARGET_CHARS = 256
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
class _AuxFileOrigin:
    origin: AuxMappingOrigin
    compile_target: str | None = None
    engine: str | None = None
    attempt_ordinal: int | None = None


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
        if candidate.name.casefold() in {"main.tex", "paper.tex"}:
            score += 5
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
    cancelled = False
    return_code: int | None = None

    try:
        if stdout is None:
            raise RuntimeError("compiler output pipe was not created")
        output_fd = stdout.fileno()
        os.set_blocking(output_fd, False)
        selector = selectors.DefaultSelector()
        selector.register(output_fd, selectors.EVENT_READ)
        while True:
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
    return AuxProcessOutcome(
        return_code=return_code,
        timed_out=timed_out,
        cancelled=cancelled,
        diagnostic=_diagnostic_text(bytes(captured), truncated=output_limited),
        resource_limit="diagnostic_output_bytes" if output_limited else None,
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
    labels, bibliography, _ = _parse_aux_files_with_definitions(workspace, limits)
    return labels, bibliography


def _parse_aux_files_with_definitions(
    workspace: Path,
    limits: AuxCompilationLimits,
) -> tuple[
    dict[SourceLabelKey, str],
    dict[str, str],
    dict[SourceLabelKey, tuple[_AuxLabelDefinition, ...]],
]:
    labels: dict[SourceLabelKey, str] = {}
    bibliography: dict[str, str] = {}
    definitions: dict[SourceLabelKey, list[_AuxLabelDefinition]] = {}

    def check_mapping_limit() -> None:
        if len(labels) + len(bibliography) > limits.max_recovered_mappings:
            raise AuxOutputError("AUX output exceeds the mapping-count limit")

    for aux_file in _bounded_aux_paths(workspace, limits):
        relative = aux_file.relative_to(workspace).as_posix()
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
                if label not in labels:
                    labels[label] = value
                    check_mapping_limit()
            elif not value:
                raise AuxOutputError("AUX output contains an invalid mapping")
            elif key not in bibliography:
                bibliography[key] = value
                check_mapping_limit()
    return (
        labels,
        bibliography,
        {label: tuple(rows) for label, rows in definitions.items()},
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


def _label_evidence(
    labels: Mapping[SourceLabelKey, str],
    definitions: Mapping[SourceLabelKey, tuple[_AuxLabelDefinition, ...]],
    file_origins: Mapping[str, _AuxFileOrigin],
) -> dict[SourceLabelKey, AuxLabelMappingEvidence]:
    evidence: dict[SourceLabelKey, AuxLabelMappingEvidence] = {}
    for label, display_number in labels.items():
        rows = definitions.get(label, ())
        if not rows:
            continue
        first = rows[0]
        origin = file_origins.get(first.aux_file, _AuxFileOrigin("retained_source"))
        evidence[label] = AuxLabelMappingEvidence(
            source_label=label,
            display_number=display_number,
            origin=origin.origin,
            aux_file=first.aux_file,
            compile_target=origin.compile_target,
            engine=origin.engine,
            attempt_ordinal=origin.attempt_ordinal,
            definition_count=len(rows),
            internally_consistent=len({row.display_number for row in rows}) == 1,
        )
    return evidence


def _sanitize_diagnostic(text: str, workspace: Path, limit: int) -> str:
    printable = "".join(
        char if char in {"\n", "\t"} or char.isprintable() else "?" for char in text
    )
    return printable.replace(str(workspace), "<workspace>")[:limit]


def _attempt_diagnostic_message(
    *,
    ordinal: int,
    engine: str,
    relative_target: Path,
    message: str,
) -> str:
    target = relative_target.as_posix().encode("unicode_escape").decode("ascii")
    if len(target) > _MAX_DIAGNOSTIC_TARGET_CHARS:
        target = f"{target[: _MAX_DIAGNOSTIC_TARGET_CHARS - 3]}..."
    return f"attempt {ordinal} (engine={engine}, target={target}): {message}"


def _metadata(*, timeout_seconds: float, duration_ms: int) -> dict[str, object]:
    profile = HISTORICAL_AUX_COMPILATION_PROFILE
    if timeout_seconds != 45.0:
        profile = f"{profile}-timeout-override"
    return {
        "compilation_profile": profile,
        "runner_profile": TRUSTED_ARXIV_LOCAL_PROFILE,
        "runner_policy_version": _RUNNER_POLICY_VERSION,
        "aux_parser_version": _AUX_PARSER_VERSION,
        "per_attempt_timeout_seconds": timeout_seconds,
        "duration_ms": duration_ms,
    }


def _diagnostic_result(
    status: AuxStatus,
    code: str,
    message: str,
    *,
    metadata: Mapping[str, object] | None = None,
    severity: DiagnosticSeverity = "warning",
    had_errors: bool = True,
    attempt_count: int = 0,
    engine: str | None = None,
) -> AuxCompilationResult:
    return AuxCompilationResult(
        status=status,
        attempt_count=attempt_count,
        engine=engine,
        had_errors=had_errors,
        diagnostics=(
            TexSourceDiagnostic(code=code, message=message, severity=severity),
        ),
        metadata=metadata or {},
    )


def compile_aux(
    source_root: Path,
    *,
    timeout_seconds: float = 45.0,
    limits: AuxCompilationLimits | None = None,
    runner: AuxProcessRunner | None = None,
    cancellation_event: Event | None = None,
) -> AuxCompilationResult:
    """Run the fixed, best-effort root/engine strategy in one safe workspace.

    At most three ranked roots use one ``pdflatex`` and one ``lualatex`` attempt
    each. Any attempt that yields a usable bounded label or bibliography mapping
    wins immediately; earlier diagnostics and ``had_errors`` preserve degraded
    history. A final bounded parse may recover source-supplied/generated mappings
    without assigning a successful engine. Cancellation remains terminal.
    """

    selected_limits = limits or AuxCompilationLimits()
    selected_runner = runner or _default_runner
    started = time.monotonic()

    def metadata() -> dict[str, object]:
        return _metadata(
            timeout_seconds=timeout_seconds,
            duration_ms=int((time.monotonic() - started) * 1000),
        )

    if cancellation_event is not None and cancellation_event.is_set():
        return _diagnostic_result(
            "cancelled",
            "aux_compilation_cancelled",
            "AUX compilation was cancelled",
            metadata=metadata(),
        )
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        return _diagnostic_result(
            "failed",
            "aux_configuration_invalid",
            "AUX timeout configuration must be valid",
            metadata=metadata(),
            severity="error",
        )
    try:
        resolved_root = _validate_source_tree(source_root)
    except ValueError as exc:
        return _diagnostic_result(
            "failed",
            "aux_input_invalid",
            str(exc),
            metadata=metadata(),
            severity="error",
        )
    try:
        targets = _rank_compile_targets(resolved_root, selected_limits)
    except AuxOutputError as exc:
        return _diagnostic_result(
            "resource_limited",
            "aux_compile_targets_resource_limited",
            str(exc),
            metadata=metadata(),
            severity="error",
        )
    if not targets:
        return _diagnostic_result(
            "unavailable",
            "aux_no_compile_targets",
            "source tree contains no readable TeX compile targets",
            metadata=metadata(),
            had_errors=False,
        )

    attempt_count = 0
    had_errors = False
    error_kinds: list[str] = []
    diagnostics: list[TexSourceDiagnostic] = []
    unavailable_engines: set[str] = set()

    def record(
        code: str, message: str, *, severity: DiagnosticSeverity = "warning"
    ) -> None:
        if len(diagnostics) < _MAX_RESULT_DIAGNOSTICS:
            diagnostics.append(
                TexSourceDiagnostic(code=code, message=message, severity=severity)
            )

    def result(
        status: AuxStatus,
        *,
        engine: str | None = None,
        labels: Mapping[SourceLabelKey, str] | None = None,
        bibliography: Mapping[str, str] | None = None,
        label_evidence: Mapping[SourceLabelKey, AuxLabelMappingEvidence] | None = None,
    ) -> AuxCompilationResult:
        return AuxCompilationResult(
            status=status,
            attempt_count=attempt_count,
            engine=engine,
            label_to_display_number=labels or {},
            label_mapping_evidence=label_evidence or {},
            bibliography_key_to_marker=bibliography or {},
            had_errors=had_errors,
            diagnostics=tuple(diagnostics),
            metadata=metadata(),
        )

    with tempfile.TemporaryDirectory(prefix="math_reader_aux_") as raw_tmp:
        workspace = Path(raw_tmp).resolve()
        source_workspace = workspace / "source"
        # Historical source-supplied AUX and later generated files are retained,
        # but every parse remains subject to the same explicit AUX bounds.
        shutil.copytree(resolved_root, source_workspace)
        environment = _safe_environment(workspace)
        try:
            previous_fingerprints = _aux_file_fingerprints(
                source_workspace, selected_limits
            )
        except (OSError, ValueError):
            previous_fingerprints = {}
            provenance_snapshot_valid = False
        else:
            provenance_snapshot_valid = True
        file_origins = {
            relative: _AuxFileOrigin("retained_source")
            for relative in previous_fingerprints
        }
        for relative_target in targets:
            target = source_workspace / relative_target
            for engine in _HISTORICAL_ENGINES:
                if cancellation_event is not None and cancellation_event.is_set():
                    had_errors = True
                    record(
                        "aux_compilation_cancelled",
                        "AUX compilation was cancelled",
                    )
                    return result("cancelled")
                if engine in unavailable_engines:
                    continue
                attempt_count += 1

                def attempt_message(message: str) -> str:
                    return _attempt_diagnostic_message(
                        ordinal=attempt_count,
                        engine=engine,
                        relative_target=relative_target,
                        message=message,
                    )

                outcome = selected_runner(
                    args=(
                        engine,
                        "-interaction=nonstopmode",
                        "-file-line-error",
                        "-draftmode",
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
                except (OSError, ValueError):
                    current_fingerprints = previous_fingerprints
                    provenance_snapshot_valid = False
                changed_aux_files = {
                    relative
                    for relative, fingerprint in current_fingerprints.items()
                    if previous_fingerprints.get(relative) != fingerprint
                }
                origin: AuxMappingOrigin = (
                    "fresh_success"
                    if provenance_snapshot_valid
                    and outcome.return_code == 0
                    and not outcome.runtime_unavailable
                    and not outcome.timed_out
                    and not outcome.cancelled
                    and outcome.resource_limit is None
                    else "degraded_attempt"
                )
                current_origin = _AuxFileOrigin(
                    origin,
                    compile_target=relative_target.as_posix(),
                    engine=engine,
                    attempt_ordinal=attempt_count,
                )
                for relative in changed_aux_files:
                    file_origins[relative] = current_origin
                for relative in set(file_origins) - set(current_fingerprints):
                    del file_origins[relative]
                previous_fingerprints = current_fingerprints

                diagnostic = _sanitize_diagnostic(
                    outcome.diagnostic,
                    workspace,
                    selected_limits.max_diagnostic_chars,
                )
                if outcome.cancelled:
                    had_errors = True
                    record(
                        "aux_compilation_cancelled",
                        attempt_message(diagnostic or "AUX compilation was cancelled"),
                    )
                    return result("cancelled")
                if outcome.runtime_unavailable:
                    had_errors = True
                    error_kinds.append("unavailable")
                    unavailable_engines.add(engine)
                    record(
                        "aux_compiler_unavailable",
                        attempt_message(diagnostic or "compiler is unavailable"),
                    )
                    continue
                if outcome.timed_out:
                    had_errors = True
                    error_kinds.append("timeout")
                    record(
                        "aux_compilation_timed_out",
                        attempt_message(diagnostic or "compilation timed out"),
                    )
                    continue
                if outcome.resource_limit is not None:
                    had_errors = True
                    error_kinds.append("resource")
                    record(
                        "aux_compilation_resource_limited",
                        attempt_message(
                            diagnostic or "AUX compiler exceeded an output limit"
                        ),
                    )
                    continue
                if outcome.return_code is None:
                    had_errors = True
                    error_kinds.append("launch")
                    record(
                        "aux_compilation_failed",
                        attempt_message(diagnostic or "AUX compiler launch failed"),
                    )
                    continue

                if outcome.return_code != 0:
                    had_errors = True
                    error_kinds.append("nonzero")
                    record(
                        "aux_compilation_partial",
                        attempt_message(diagnostic or "AUX compiler exited nonzero"),
                    )
                try:
                    labels, bibliography, definitions = (
                        _parse_aux_files_with_definitions(
                            source_workspace, selected_limits
                        )
                    )
                except (OSError, ValueError) as exc:
                    had_errors = True
                    error_kinds.append("output")
                    detail = _sanitize_diagnostic(
                        str(exc),
                        workspace,
                        selected_limits.max_diagnostic_chars,
                    )
                    record(
                        "aux_output_invalid",
                        attempt_message(detail or "AUX output parsing failed"),
                        severity="error",
                    )
                    continue
                if labels or bibliography:
                    return result(
                        "available",
                        engine=engine,
                        labels=labels,
                        bibliography=bibliography,
                        label_evidence=_label_evidence(
                            labels, definitions, file_origins
                        ),
                    )

        # The historical implementation performed one last parse after all
        # process attempts. This can recover bounded source-supplied AUX facts
        # without inventing a successful engine.
        try:
            labels, bibliography, definitions = _parse_aux_files_with_definitions(
                source_workspace, selected_limits
            )
        except (OSError, ValueError) as exc:
            had_errors = True
            error_kinds.append("output")
            detail = _sanitize_diagnostic(
                str(exc),
                workspace,
                selected_limits.max_diagnostic_chars,
            )
            record(
                "aux_output_invalid",
                detail or "final AUX output parsing failed",
                severity="error",
            )
            return result("failed")
        if labels or bibliography:
            return result(
                "available",
                labels=labels,
                bibliography=bibliography,
                label_evidence=_label_evidence(labels, definitions, file_origins),
            )
        if not diagnostics:
            record(
                "aux_compilation_failed",
                "AUX compilation produced no usable mappings",
            )
        if unavailable_engines == set(_HISTORICAL_ENGINES):
            return result("unavailable")
        if error_kinds and set(error_kinds) == {"timeout"}:
            return result("timed_out")
        if error_kinds and set(error_kinds) == {"resource"}:
            return result("resource_limited")
        return result("failed")


__all__ = [
    "AuxCompilationLimits",
    "AuxOutputError",
    "AuxProcessOutcome",
    "AuxProcessRunner",
    "HISTORICAL_AUX_COMPILATION_PROFILE",
    "TRUSTED_ARXIV_LOCAL_PROFILE",
    "compile_aux",
]
