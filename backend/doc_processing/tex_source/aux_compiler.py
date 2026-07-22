"""One-shot AUX compilation for a selected trusted TeX document root.

arXiv source is trusted-but-fallible enrichment input, not hostile untrusted
code.  A private temporary workspace, symlink checks, ``-no-shell-escape``, a
scrubbed environment, subprocess timeout and process-group cleanup, archive
limits, and AUX output limits are pragmatic safeguards, not a sandbox.

``timeout_seconds`` bounds compiler execution across at most two passes.  The
bounded local copy and AUX parse are ordinary filesystem work, not a hard
adversarial wall-clock contract.  Source extraction chooses one root and this
module tries it with one configured engine; neither root nor engine fallback is
performed.  Useful mappings survive a nonzero TeX exit, while every typed AUX
failure leaves structural TeX extraction and the OCR/LLM path available.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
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
    normalize_source_label_key,
)

from .contracts import (
    AuxCompilationResult,
    AuxStatus,
    DiagnosticSeverity,
    TexSourceDiagnostic,
)


TRUSTED_ARXIV_LOCAL_PROFILE = "trusted_arxiv_local_profile"
_RUNNER_POLICY_VERSION = "trusted-arxiv-local-v3"
_AUX_PARSER_VERSION = "aux-parser-v3"
_SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"
_AUX_DIRECTIVE_RE = re.compile(
    r"^[ \t]*\\(newlabel|bibcite)(?![A-Za-z@])",
    re.MULTILINE,
)
_STALE_COMPILER_OUTPUTS = (
    ".aux",
    ".fls",
    ".fdb_latexmk",
    ".log",
    ".out",
    ".synctex.gz",
    ".toc",
)


@dataclass(frozen=True, slots=True)
class AuxCompilationLimits:
    """Direct output limits for one temporary AUX compilation."""

    max_process_output_bytes: int = 256 * 1024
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


def _confined_relative_path(raw_path: str) -> Path:
    posix = PurePosixPath(raw_path)
    if (
        not raw_path
        or "\x00" in raw_path
        or "\\" in raw_path
        or posix.is_absolute()
        or any(part in {"", ".", ".."} for part in posix.parts)
    ):
        raise ValueError("AUX source path is not a confined relative path")
    return Path(*posix.parts)


def _validate_source_tree(source_root: Path, selected_root: str) -> tuple[Path, Path]:
    if source_root.is_symlink():
        raise ValueError("AUX source root must not be a symbolic link")
    resolved_root = source_root.resolve()
    if not resolved_root.is_dir():
        raise ValueError("AUX source root is not a directory")
    relative_root = _confined_relative_path(selected_root)
    selected = resolved_root / relative_root
    if selected.is_symlink():
        raise ValueError("AUX selected root must not be a symbolic link")
    resolved_selected = selected.resolve()
    if (
        not resolved_selected.is_relative_to(resolved_root)
        or not resolved_selected.is_file()
    ):
        raise ValueError("AUX selected root is missing or escaped the source tree")

    for raw_directory, directory_names, file_names in os.walk(
        resolved_root,
        topdown=True,
        followlinks=False,
    ):
        directory = Path(raw_directory)
        for name in (*directory_names, *file_names):
            if (directory / name).is_symlink():
                raise ValueError("AUX source tree contains a symbolic link")
    return resolved_root, relative_root


def _ignore_stale_compiler_outputs(_directory: str, names: list[str]) -> list[str]:
    return [
        name
        for name in names
        if name.startswith(".aux-compiler-output-")
        or name.casefold().endswith(_STALE_COMPILER_OUTPUTS)
    ]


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
) -> tuple[dict[str, str], dict[str, str]]:
    labels: dict[str, str] = {}
    bibliography: dict[str, str] = {}

    def check_mapping_limit() -> None:
        if len(labels) + len(bibliography) > limits.max_recovered_mappings:
            raise AuxOutputError("AUX output exceeds the mapping-count limit")

    for aux_file in _bounded_aux_paths(workspace, limits):
        with aux_file.open("rb") as handle:
            payload = handle.read(limits.max_aux_file_bytes + 1)
        if len(payload) > limits.max_aux_file_bytes:
            raise AuxOutputError("AUX output exceeds the per-file byte limit")
        text = payload.decode("utf-8", errors="replace")
        for kind, raw_key, raw_value in _parse_mapping_directives(text):
            key = raw_key.strip()
            value = raw_value.strip()
            if len(key) > 256 or len(value) > 128:
                raise AuxOutputError("AUX output contains an oversized mapping")
            if not key or not value:
                raise AuxOutputError("AUX output contains an invalid mapping")
            if kind == "newlabel":
                label = normalize_source_label_key(key)
                if not label:
                    raise AuxOutputError("AUX output contains an invalid label mapping")
                if label not in labels:
                    labels[label] = value
                    check_mapping_limit()
            elif key not in bibliography:
                bibliography[key] = value
                check_mapping_limit()
    return labels, bibliography


def _sanitize_diagnostic(text: str, workspace: Path, limit: int) -> str:
    printable = "".join(
        char if char in {"\n", "\t"} or char.isprintable() else "?" for char in text
    )
    return printable.replace(str(workspace), "<workspace>")[:limit]


def _metadata(
    *,
    engine: str,
    selected_root: str,
    pass_count: int,
    return_codes: Sequence[int | None],
    duration_ms: int,
) -> dict[str, object]:
    return {
        "runner_profile": TRUSTED_ARXIV_LOCAL_PROFILE,
        "runner_policy_version": _RUNNER_POLICY_VERSION,
        "aux_parser_version": _AUX_PARSER_VERSION,
        "engine": engine,
        "selected_root": selected_root,
        "pass_count": pass_count,
        "return_codes": list(return_codes),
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
    attempted: bool = False,
    engine: str | None = None,
) -> AuxCompilationResult:
    return AuxCompilationResult(
        status=status,
        attempted=attempted,
        engine=engine,
        had_errors=had_errors,
        diagnostics=(
            TexSourceDiagnostic(code=code, message=message, severity=severity),
        ),
        metadata=metadata or {},
    )


def compile_aux(
    source_root: Path,
    selected_root: str,
    *,
    engine: str,
    timeout_seconds: float,
    limits: AuxCompilationLimits | None = None,
    runner: AuxProcessRunner | None = None,
    cancellation_event: Event | None = None,
) -> AuxCompilationResult:
    """Compile one selected root with one engine and at most two shared passes."""

    selected_limits = limits or AuxCompilationLimits()
    selected_runner = runner or _default_runner
    started = time.monotonic()
    if cancellation_event is not None and cancellation_event.is_set():
        return _diagnostic_result(
            "failed",
            "aux_compilation_cancelled",
            "AUX compilation was cancelled",
        )
    if not engine.strip() or "\x00" in engine or timeout_seconds <= 0:
        return _diagnostic_result(
            "failed",
            "aux_configuration_invalid",
            "AUX engine and timeout configuration must be valid",
            severity="error",
        )
    try:
        resolved_root, relative_root = _validate_source_tree(source_root, selected_root)
    except ValueError as exc:
        return _diagnostic_result(
            "failed", "aux_input_invalid", str(exc), severity="error"
        )

    outcomes: list[AuxProcessOutcome] = []
    diagnostics: list[str] = []

    def current_metadata() -> dict[str, object]:
        return _metadata(
            engine=engine,
            selected_root=selected_root,
            pass_count=len(outcomes),
            return_codes=[item.return_code for item in outcomes],
            duration_ms=int((time.monotonic() - started) * 1000),
        )

    def timeout_result(message: str = "") -> AuxCompilationResult:
        return _diagnostic_result(
            "timed_out",
            "aux_compilation_timed_out",
            message or "AUX compilation exceeded its overall timeout",
            metadata=current_metadata(),
            attempted=True,
            engine=engine,
        )

    with tempfile.TemporaryDirectory(prefix="math_reader_aux_") as raw_tmp:
        workspace = Path(raw_tmp).resolve()
        source_workspace = workspace / "source"
        shutil.copytree(
            resolved_root,
            source_workspace,
            ignore=_ignore_stale_compiler_outputs,
        )
        target = source_workspace / relative_root
        environment = _safe_environment(workspace)
        deadline = time.monotonic() + timeout_seconds
        for pass_index in range(2):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return timeout_result()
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
                timeout_seconds=remaining,
                termination_grace_seconds=selected_limits.termination_grace_seconds,
                max_output_bytes=selected_limits.max_process_output_bytes,
                cancellation_event=cancellation_event,
            )
            outcomes.append(outcome)
            diagnostics.append(
                _sanitize_diagnostic(
                    outcome.diagnostic,
                    workspace,
                    selected_limits.max_diagnostic_chars,
                )
            )
            metadata = current_metadata()
            if outcome.cancelled:
                return _diagnostic_result(
                    "failed",
                    "aux_compilation_cancelled",
                    "AUX compilation was cancelled",
                    metadata=metadata,
                    attempted=True,
                    engine=engine,
                )
            if time.monotonic() >= deadline:
                return timeout_result()
            if outcome.runtime_unavailable:
                status = "unavailable" if pass_index == 0 else "failed"
                attempted = status == "failed"
                return _diagnostic_result(
                    status,
                    (
                        "aux_compiler_unavailable"
                        if status == "unavailable"
                        else "aux_compilation_failed"
                    ),
                    diagnostics[-1] or "configured AUX compiler is unavailable",
                    metadata=metadata,
                    had_errors=status == "failed",
                    attempted=attempted,
                    engine=engine if attempted else None,
                )
            if outcome.timed_out:
                return timeout_result(diagnostics[-1])
            if outcome.resource_limit is not None or outcome.return_code is None:
                return _diagnostic_result(
                    "failed",
                    "aux_compilation_failed",
                    diagnostics[-1]
                    or "AUX compiler launch or diagnostic output failed",
                    metadata=metadata,
                    attempted=True,
                    engine=engine,
                )
            if outcome.return_code != 0:
                break

        metadata = current_metadata()
        try:
            labels, bibliography = _parse_aux_files(source_workspace, selected_limits)
        except (OSError, ValueError) as exc:
            return _diagnostic_result(
                "failed",
                "aux_output_invalid",
                str(exc),
                metadata=metadata,
                severity="error",
                attempted=True,
                engine=engine,
            )
        mappings_available = bool(labels or bibliography)
        had_errors = any(outcome.return_code != 0 for outcome in outcomes)
        if mappings_available:
            return AuxCompilationResult(
                status="available",
                attempted=True,
                engine=engine,
                label_to_display_number=labels,
                bibliography_key_to_marker=bibliography,
                had_errors=had_errors,
                diagnostics=(
                    (
                        TexSourceDiagnostic(
                            code="aux_compilation_partial",
                            message=diagnostics[-1]
                            or "AUX mappings were recovered from a nonzero compiler exit",
                        )
                    ),
                )
                if had_errors
                else (),
                metadata=metadata,
            )
        return _diagnostic_result(
            "failed",
            "aux_compilation_failed",
            diagnostics[-1] or "AUX compilation produced no usable mappings",
            metadata=metadata,
            attempted=True,
            engine=engine,
        )


__all__ = [
    "AuxCompilationLimits",
    "AuxOutputError",
    "AuxProcessOutcome",
    "AuxProcessRunner",
    "TRUSTED_ARXIV_LOCAL_PROFILE",
    "compile_aux",
]
