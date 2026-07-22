"""Canonical bounded AUX execution and parsing for trusted TeX source trees.

These controls provide reliability for the trusted canonical-arXiv profile. They
are not aggregate hostile-workload isolation and do not sandbox TeX filesystem,
Lua, or network access.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import resource
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Protocol

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)

from .contracts import (
    AuxCompilationInput,
    AuxCompilationResult,
    AuxRootCandidate,
    AuxStatus,
    TexSourceDiagnostic,
)


_NEWLABEL_RE = re.compile(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}")
_BIBCITE_RE = re.compile(r"\\bibcite\{([^}]*)\}\{([^}]*)\}")
_SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"
_DEFAULT_ENGINES = ("pdflatex", "lualatex")
TRUSTED_ARXIV_LOCAL_PROFILE = "trusted_arxiv_local_profile"


@dataclass(frozen=True, slots=True)
class AuxResourceLimits:
    """Per-process POSIX reliability limits for one trusted local attempt."""

    cpu_seconds: int = 45
    address_space_bytes: int = 1024 * 1024 * 1024
    output_file_bytes: int = 16 * 1024 * 1024
    process_count: int = 32

    def __post_init__(self) -> None:
        if (
            min(
                self.cpu_seconds,
                self.address_space_bytes,
                self.output_file_bytes,
                self.process_count,
            )
            <= 0
        ):
            raise ValueError("AUX resource limits must be positive")


@dataclass(frozen=True, slots=True)
class RestrictedAuxCompilerPolicy:
    """Versioned attempt/parser policy included in durable cache identity."""

    policy_version: str = "trusted-arxiv-local-v2"
    aux_parser_version: str = "aux-parser-v2"
    timeout_seconds: float = 45.0
    termination_grace_seconds: float = 1.0
    max_roots: int = 3
    engines: tuple[str, ...] = _DEFAULT_ENGINES
    max_aux_files: int = 64
    max_aux_file_bytes: int = 2 * 1024 * 1024
    max_aux_total_bytes: int = 8 * 1024 * 1024
    max_aux_path_depth: int = 12
    max_recovered_mappings: int = 20_000
    max_diagnostic_chars: int = 2_000
    resources: AuxResourceLimits = field(default_factory=AuxResourceLimits)

    def __post_init__(self) -> None:
        if not self.policy_version or not self.aux_parser_version:
            raise ValueError("AUX policy and parser versions are required")
        if self.timeout_seconds <= 0 or self.termination_grace_seconds < 0:
            raise ValueError("AUX timeouts must be non-negative and bounded")
        if self.max_roots <= 0 or not self.engines:
            raise ValueError("AUX compilation requires roots and engines")
        if any(
            value <= 0
            for value in (
                self.max_aux_files,
                self.max_aux_file_bytes,
                self.max_aux_total_bytes,
                self.max_aux_path_depth,
                self.max_recovered_mappings,
            )
        ):
            raise ValueError("aggregate AUX parser limits must be positive")
        if self.max_diagnostic_chars < 0:
            raise ValueError("AUX diagnostic limit must be non-negative")


@dataclass(frozen=True, slots=True)
class AuxProcessOutcome:
    """Result returned by an injected bounded process runner."""

    return_code: int | None
    timed_out: bool
    diagnostic: str = ""
    resource_limit: str | None = None
    runtime_unavailable: bool = False


@dataclass(frozen=True, slots=True)
class AuxAttemptRecord:
    root: str
    engine: str
    return_code: int | None
    timed_out: bool
    mappings_recovered: bool
    duration_ms: int
    diagnostic_excerpt: str
    resource_limit: str | None = None


class AuxProcessRunner(Protocol):
    def __call__(
        self,
        *,
        args: Sequence[str],
        cwd: Path,
        environment: Mapping[str, str],
        timeout_seconds: float,
        termination_grace_seconds: float,
        limits: AuxResourceLimits,
        max_output_bytes: int,
    ) -> AuxProcessOutcome: ...


class AuxOutputLimitError(ValueError):
    """A cumulative parser limit was exceeded."""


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


def _effective_candidates(
    compilation_input: AuxCompilationInput,
) -> tuple[AuxRootCandidate, ...]:
    if compilation_input.candidate_roots:
        return compilation_input.candidate_roots
    return (
        AuxRootCandidate(
            compilation_input.selected_root,
            compilation_input.reachable_files,
        ),
    )


def _validate_compilation_input(
    compilation_input: AuxCompilationInput,
) -> tuple[dict[str, Path], tuple[AuxRootCandidate, ...]]:
    source_root = compilation_input.source_root.resolve()
    if not source_root.is_dir():
        raise ValueError("AUX source root is not a directory")
    candidates = _effective_candidates(compilation_input)
    files: dict[str, Path] = {}
    for candidate in candidates:
        _confined_relative_path(candidate.root)
        for raw_relative in candidate.reachable_files:
            relative = _confined_relative_path(raw_relative)
            source = source_root / relative
            if source.is_symlink():
                raise ValueError("AUX source graph contains a symbolic link")
            resolved = source.resolve()
            if not resolved.is_relative_to(source_root) or not resolved.is_file():
                raise ValueError("AUX source graph contains a missing or escaped file")
            files[raw_relative] = resolved
    return files, candidates


def aux_cache_key(
    compilation_input: AuxCompilationInput,
    *,
    compiler_identity: str,
    policy: RestrictedAuxCompilerPolicy,
) -> str:
    """Return the complete immutable execution/parser cache identity."""

    candidates = _effective_candidates(compilation_input)
    digest = hashlib.sha256()
    for value in (
        compilation_input.source_artifact_hash or "directory-source",
        compilation_input.source_tree_hash,
        compilation_input.selected_root,
        compiler_identity,
        compilation_input.source_graph_contract_version,
        json.dumps(asdict(policy), sort_keys=True, separators=(",", ":")),
    ):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    for candidate in candidates:
        digest.update(candidate.root.encode("utf-8"))
        digest.update(b"\0")
        for relative in candidate.reachable_files:
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
        digest.update(b"\xff")
    return digest.hexdigest()


def _copy_candidate_files(
    files: Mapping[str, Path],
    candidate: AuxRootCandidate,
    destination: Path,
) -> None:
    for raw_relative in candidate.reachable_files:
        relative = _confined_relative_path(raw_relative)
        output = destination / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        with files[raw_relative].open("rb") as source, output.open("xb") as target:
            shutil.copyfileobj(source, target, length=64 * 1024)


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


def _apply_posix_limits(limits: AuxResourceLimits) -> None:
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(
        resource.RLIMIT_CPU,
        (limits.cpu_seconds, limits.cpu_seconds + 1),
    )
    resource.setrlimit(
        resource.RLIMIT_AS,
        (limits.address_space_bytes, limits.address_space_bytes),
    )
    resource.setrlimit(
        resource.RLIMIT_FSIZE,
        (limits.output_file_bytes, limits.output_file_bytes),
    )
    if hasattr(resource, "RLIMIT_NPROC"):
        resource.setrlimit(
            resource.RLIMIT_NPROC,
            (limits.process_count, limits.process_count),
        )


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
    grace_seconds: float,
) -> None:
    """Terminate descendants even when the process-group leader exits first."""

    if _process_group_exists(process_group_id):
        try:
            os.killpg(process_group_id, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace_seconds
    while _process_group_exists(process_group_id) and time.monotonic() < deadline:
        if process.poll() is None:
            try:
                process.wait(timeout=min(0.02, max(0.0, deadline - time.monotonic())))
            except subprocess.TimeoutExpired:
                pass
        time.sleep(0.01)
    if _process_group_exists(process_group_id):
        try:
            os.killpg(process_group_id, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        try:
            process.wait(timeout=max(0.1, grace_seconds))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    reap_deadline = time.monotonic() + max(1.0, grace_seconds)
    while _process_group_exists(process_group_id) and time.monotonic() < reap_deadline:
        time.sleep(0.01)


def _read_bounded_output(path: Path, max_bytes: int) -> str:
    try:
        with path.open("rb") as handle:
            payload = handle.read(max_bytes + 1)
    except OSError:
        return ""
    truncated = len(payload) > max_bytes
    text = payload[:max_bytes].decode("utf-8", errors="replace")
    return f"{text}\n[output truncated]" if truncated else text


def default_aux_process_runner(
    *,
    args: Sequence[str],
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: float,
    termination_grace_seconds: float,
    limits: AuxResourceLimits,
    max_output_bytes: int,
) -> AuxProcessOutcome:
    """Run one engine in a private process group and clean every exit path."""

    output_path = cwd / ".aux-compiler-output"
    with output_path.open("xb") as output:
        try:
            process = subprocess.Popen(
                list(args),
                cwd=cwd,
                env=dict(environment),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=lambda: _apply_posix_limits(limits),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return AuxProcessOutcome(
                return_code=None,
                timed_out=False,
                diagnostic=f"compiler launch unavailable: {exc.__class__.__name__}",
                runtime_unavailable=True,
            )
        # start_new_session makes the leader PID the immutable process-group ID;
        # retain it even if the leader exits before cleanup begins.
        process_group_id = process.pid
        timed_out = False
        try:
            try:
                return_code = process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                return_code = None
        except BaseException:
            _terminate_process_group(
                process,
                process_group_id,
                termination_grace_seconds,
            )
            raise
        _terminate_process_group(
            process,
            process_group_id,
            termination_grace_seconds,
        )
        output.flush()
    resource_limit = None
    if return_code is not None and return_code < 0:
        resource_limit = f"signal_{-return_code}"
    return AuxProcessOutcome(
        return_code=return_code,
        timed_out=timed_out,
        diagnostic=_read_bounded_output(output_path, max_output_bytes),
        resource_limit=resource_limit,
    )


def _bounded_aux_paths(
    workspace: Path,
    policy: RestrictedAuxCompilerPolicy,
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
        relative_directory = directory.relative_to(workspace)
        if len(relative_directory.parts) > policy.max_aux_path_depth:
            raise AuxOutputLimitError("AUX output exceeds the path-depth limit")
        directory_names.sort()
        file_names.sort()
        for name in tuple(directory_names):
            child = directory / name
            if child.is_symlink():
                raise AuxOutputLimitError(
                    "AUX output contains a symbolic-link directory"
                )
        for name in file_names:
            if not name.casefold().endswith(".aux"):
                continue
            aux_file = directory / name
            relative = aux_file.relative_to(workspace)
            if len(relative.parts) > policy.max_aux_path_depth:
                raise AuxOutputLimitError("AUX output exceeds the path-depth limit")
            if aux_file.is_symlink():
                raise AuxOutputLimitError("AUX output contains a symbolic link")
            resolved = aux_file.resolve()
            if not resolved.is_relative_to(resolved_workspace):
                raise AuxOutputLimitError("AUX output escaped the private workspace")
            size = aux_file.stat().st_size
            file_count += 1
            total_bytes += size
            if file_count > policy.max_aux_files:
                raise AuxOutputLimitError("AUX output exceeds the file-count limit")
            if size > policy.max_aux_file_bytes:
                raise AuxOutputLimitError("AUX output exceeds the per-file byte limit")
            if total_bytes > policy.max_aux_total_bytes:
                raise AuxOutputLimitError("AUX output exceeds the total-byte limit")
            yield aux_file


def parse_aux_outputs(
    workspace: Path,
    policy: RestrictedAuxCompilerPolicy,
) -> tuple[dict[str, str], dict[str, str]]:
    """Parse deterministic AUX mappings under cumulative explicit bounds."""

    labels: dict[str, str] = {}
    bibliography: dict[str, str] = {}

    def check_mapping_limit() -> None:
        if len(labels) + len(bibliography) > policy.max_recovered_mappings:
            raise AuxOutputLimitError("AUX output exceeds the mapping-count limit")

    for aux_file in _bounded_aux_paths(workspace, policy):
        with aux_file.open("rb") as handle:
            payload = handle.read(policy.max_aux_file_bytes + 1)
        if len(payload) > policy.max_aux_file_bytes:
            raise AuxOutputLimitError("AUX output exceeds the per-file byte limit")
        text = payload.decode("utf-8", errors="replace")
        for match in _NEWLABEL_RE.finditer(text):
            raw_label, raw_number = match.groups()
            if len(raw_label) > 256 or len(raw_number) > 128:
                continue
            label = normalize_reference_label_canonical(raw_label)
            number = normalize_reference_label_canonical(raw_number)
            if label and number and label not in labels:
                labels[label] = number
                check_mapping_limit()
        for match in _BIBCITE_RE.finditer(text):
            key, marker = (part.strip() for part in match.groups())
            if (
                key
                and marker
                and len(key) <= 256
                and len(marker) <= 128
                and key not in bibliography
            ):
                bibliography[key] = marker
                check_mapping_limit()
    return labels, bibliography


def _sanitize_diagnostic(text: str, workspace: Path, limit: int) -> str:
    printable = "".join(
        character if character in {"\n", "\t"} or character.isprintable() else "?"
        for character in text
    )
    return printable.replace(str(workspace), "<workspace>")[:limit]


def _cached_result(result: AuxCompilationResult) -> AuxCompilationResult:
    return AuxCompilationResult(
        status=result.status,
        label_to_display_number=dict(result.label_to_display_number),
        bibliography_key_to_marker=dict(result.bibliography_key_to_marker),
        had_errors=result.had_errors,
        diagnostics=result.diagnostics,
        metadata={**result.metadata, "cache_hit": True},
    )


class RestrictedAuxCompiler:
    """Best-effort canonical compiler shared by application and research adapters."""

    def __init__(
        self,
        *,
        compiler_identity: str,
        policy: RestrictedAuxCompilerPolicy | None = None,
        runner: AuxProcessRunner | None = None,
        require_unprivileged: bool = True,
        cache: MutableMapping[str, AuxCompilationResult] | None = None,
    ) -> None:
        normalized_identity = compiler_identity.strip()
        if not normalized_identity or normalized_identity == "texlive-unpinned":
            raise ValueError("an immutable AUX compiler identity is required")
        self.policy = policy or RestrictedAuxCompilerPolicy()
        self.runner = runner or default_aux_process_runner
        self._compiler_identity = normalized_identity
        self.require_unprivileged = require_unprivileged
        self.cache = cache if cache is not None else {}

    @property
    def compiler_identity(self) -> str:
        return self._compiler_identity

    def compile(self, compilation_input: AuxCompilationInput) -> AuxCompilationResult:
        """Attempt ordered roots/engines and keep all failures structurally nonfatal."""

        if self.require_unprivileged and hasattr(os, "geteuid") and os.geteuid() == 0:
            return self._terminal_result(
                status="unavailable",
                code="aux_runner_privileged",
                message="local AUX runner refuses a privileged process identity",
                candidates=(),
                attempts=(),
                cache_key=None,
                started=time.monotonic(),
            )
        try:
            files, all_candidates = _validate_compilation_input(compilation_input)
        except ValueError as exc:
            return self._terminal_result(
                status="failed",
                code="aux_input_invalid",
                message=str(exc),
                candidates=(),
                attempts=(),
                cache_key=None,
                started=time.monotonic(),
            )

        candidates = all_candidates[: self.policy.max_roots]
        cache_key = aux_cache_key(
            compilation_input,
            compiler_identity=self.compiler_identity,
            policy=self.policy,
        )
        cached = self.cache.get(cache_key)
        if cached is not None and cached.status in {"available", "unavailable"}:
            return _cached_result(cached)

        started = time.monotonic()
        attempts: list[AuxAttemptRecord] = []
        missing_executable_count = 0
        parse_failure: str | None = None
        for candidate in candidates:
            for engine in self.policy.engines:
                attempt_started = time.monotonic()
                with tempfile.TemporaryDirectory(prefix="math_reader_aux_") as raw_tmp:
                    workspace = Path(raw_tmp).resolve()
                    source_workspace = workspace / "source"
                    source_workspace.mkdir(mode=0o700)
                    _copy_candidate_files(files, candidate, source_workspace)
                    target = source_workspace / _confined_relative_path(candidate.root)
                    try:
                        outcome = self.runner(
                            args=(
                                engine,
                                "-interaction=nonstopmode",
                                "-file-line-error",
                                "-draftmode",
                                "-no-shell-escape",
                                target.name,
                            ),
                            cwd=target.parent,
                            environment=_safe_environment(workspace),
                            timeout_seconds=self.policy.timeout_seconds,
                            termination_grace_seconds=self.policy.termination_grace_seconds,
                            limits=self.policy.resources,
                            max_output_bytes=self.policy.resources.output_file_bytes,
                        )
                    except Exception as exc:
                        outcome = AuxProcessOutcome(
                            return_code=None,
                            timed_out=False,
                            diagnostic=f"runner failed: {exc.__class__.__name__}",
                            resource_limit="runner_exception",
                        )
                    if outcome.runtime_unavailable:
                        missing_executable_count += 1
                    try:
                        labels, bibliography = parse_aux_outputs(
                            source_workspace,
                            self.policy,
                        )
                    except (OSError, ValueError) as exc:
                        labels, bibliography = {}, {}
                        parse_failure = str(exc)
                    mappings = bool(labels or bibliography)
                    attempts.append(
                        AuxAttemptRecord(
                            root=candidate.root,
                            engine=engine,
                            return_code=outcome.return_code,
                            timed_out=outcome.timed_out,
                            mappings_recovered=mappings,
                            duration_ms=int(
                                (time.monotonic() - attempt_started) * 1000
                            ),
                            diagnostic_excerpt=_sanitize_diagnostic(
                                outcome.diagnostic,
                                workspace,
                                self.policy.max_diagnostic_chars,
                            ),
                            resource_limit=outcome.resource_limit,
                        )
                    )
                    if mappings:
                        result = AuxCompilationResult(
                            status="available",
                            label_to_display_number=labels,
                            bibliography_key_to_marker=bibliography,
                            had_errors=(
                                outcome.return_code not in {0, None}
                                or outcome.timed_out
                                or parse_failure is not None
                            ),
                            metadata=self._metadata(
                                candidates,
                                attempts,
                                engine,
                                started,
                                cache_key=cache_key,
                                cache_hit=False,
                            ),
                        )
                        self.cache[cache_key] = result
                        return result

        total_attempts = len(attempts)
        all_missing = total_attempts > 0 and missing_executable_count == total_attempts
        any_timeout = any(attempt.timed_out for attempt in attempts)
        status: AuxStatus = (
            "unavailable" if all_missing else "timed_out" if any_timeout else "failed"
        )
        code = (
            "aux_compiler_unavailable"
            if status == "unavailable"
            else "aux_compilation_timed_out"
            if status == "timed_out"
            else "aux_output_limit_exceeded"
            if parse_failure is not None
            else "aux_compilation_failed"
        )
        message = parse_failure or (
            "AUX enrichment was unavailable; structural TeX extraction remains usable"
        )
        result = self._terminal_result(
            status=status,
            code=code,
            message=message,
            candidates=candidates,
            attempts=attempts,
            cache_key=cache_key,
            started=started,
        )
        if status == "unavailable":
            self.cache[cache_key] = result
        return result

    def _terminal_result(
        self,
        *,
        status: AuxStatus,
        code: str,
        message: str,
        candidates: Sequence[AuxRootCandidate],
        attempts: Sequence[AuxAttemptRecord],
        cache_key: str | None,
        started: float,
    ) -> AuxCompilationResult:
        return AuxCompilationResult(
            status=status,
            had_errors=status != "unavailable",
            diagnostics=(
                TexSourceDiagnostic(
                    code=code,
                    message=message,
                    severity="error" if status == "failed" else "warning",
                ),
            ),
            metadata=self._metadata(
                candidates,
                attempts,
                None,
                started,
                cache_key=cache_key,
                cache_hit=False,
            ),
        )

    def _metadata(
        self,
        candidates: Sequence[AuxRootCandidate],
        attempts: Sequence[AuxAttemptRecord],
        engine: str | None,
        started: float,
        *,
        cache_key: str | None,
        cache_hit: bool,
    ) -> dict[str, object]:
        return {
            "runner_profile": TRUSTED_ARXIV_LOCAL_PROFILE,
            "runner_policy_version": self.policy.policy_version,
            "aux_parser_version": self.policy.aux_parser_version,
            "compiler_identity": self.compiler_identity,
            "network_isolation": "not_enforced_local_profile",
            "selected_roots": [candidate.root for candidate in candidates],
            "candidate_root_closures": [
                {
                    "root": candidate.root,
                    "reachable_files": list(candidate.reachable_files),
                }
                for candidate in candidates
            ],
            "attempted_engines": [attempt.engine for attempt in attempts],
            "attempt_count": len(attempts),
            "engine": engine,
            "duration_ms": int((time.monotonic() - started) * 1000),
            "attempts": [asdict(attempt) for attempt in attempts],
            "cache_key": cache_key,
            "cache_hit": cache_hit,
        }


__all__ = [
    "AuxAttemptRecord",
    "AuxOutputLimitError",
    "AuxProcessOutcome",
    "AuxProcessRunner",
    "AuxResourceLimits",
    "RestrictedAuxCompiler",
    "RestrictedAuxCompilerPolicy",
    "TRUSTED_ARXIV_LOCAL_PROFILE",
    "aux_cache_key",
    "default_aux_process_runner",
    "parse_aux_outputs",
]
