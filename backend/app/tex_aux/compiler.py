"""Bounded local AUX compiler for trusted canonical arXiv source.

The reliability controls here are not a hostile-input security boundary. This
runner does not isolate host filesystem reads, LuaTeX APIs, or network access.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import hashlib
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
from doc_processing.tex_source import (
    AuxCompilationInput,
    AuxCompilationResult,
    TexSourceDiagnostic,
)


_NEWLABEL_RE = re.compile(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}")
_BIBCITE_RE = re.compile(r"\\bibcite\{([^}]*)\}\{([^}]*)\}")
_DOCUMENTCLASS_RE = re.compile(r"\\documentclass(?:\[[^]]*\])?\s*\{", re.I)
_SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"
_DEFAULT_ENGINES = ("pdflatex", "lualatex")
_CONVENTIONAL_ROOTS = {"main.tex": 20, "paper.tex": 18, "article.tex": 16}
TRUSTED_ARXIV_LOCAL_PROFILE = "trusted_arxiv_local_profile"


@dataclass(frozen=True, slots=True)
class AuxResourceLimits:
    """Per-process reliability limits for the trusted local runner."""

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
    """Versioned trusted-local runner and parser policy used in cache identity."""

    policy_version: str = "trusted-arxiv-local-v1"
    aux_parser_version: str = "aux-parser-v1"
    timeout_seconds: float = 45.0
    termination_grace_seconds: float = 1.0
    max_roots: int = 3
    engines: tuple[str, ...] = _DEFAULT_ENGINES
    max_aux_files: int = 64
    max_aux_file_bytes: int = 2 * 1024 * 1024
    max_diagnostic_chars: int = 2_000
    resources: AuxResourceLimits = field(default_factory=AuxResourceLimits)

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0 or self.termination_grace_seconds < 0:
            raise ValueError("AUX timeouts must be non-negative and bounded")
        if self.max_roots <= 0 or not self.engines:
            raise ValueError("AUX compilation requires roots and engines")
        if self.max_aux_files <= 0 or self.max_aux_file_bytes <= 0:
            raise ValueError("AUX parser limits must be positive")
        if self.max_diagnostic_chars < 0:
            raise ValueError("AUX diagnostic limit must be non-negative")


@dataclass(frozen=True, slots=True)
class AuxProcessOutcome:
    """Result returned by an injected bounded process runner."""

    return_code: int | None
    timed_out: bool
    diagnostic: str = ""
    resource_limit: str | None = None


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
    """Injected execution seam used by tests and alternate runner adapters."""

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


def _validate_compilation_input(
    compilation_input: AuxCompilationInput,
) -> tuple[Path, dict[str, Path]]:
    source_root = compilation_input.source_root.resolve()
    if not source_root.is_dir():
        raise ValueError("AUX source root is not a directory")
    files: dict[str, Path] = {}
    for raw_relative in compilation_input.reachable_files:
        relative = _confined_relative_path(raw_relative)
        source = source_root / relative
        if source.is_symlink():
            raise ValueError("AUX source graph contains a symbolic link")
        resolved = source.resolve()
        if not resolved.is_relative_to(source_root) or not resolved.is_file():
            raise ValueError("AUX source graph contains a missing or escaped file")
        files[raw_relative] = resolved
    selected = _confined_relative_path(compilation_input.selected_root).as_posix()
    if selected not in files:
        raise ValueError("AUX selected root is not in the reachable source graph")
    return source_root, files


def _rank_roots(selected_root: str, files: Mapping[str, Path]) -> tuple[str, ...]:
    ranked: list[tuple[int, int, str]] = []
    for relative, path in files.items():
        if path.suffix.casefold() != ".tex":
            continue
        try:
            prefix = path.read_text(encoding="utf-8", errors="replace")[:262_144]
        except OSError:
            continue
        has_documentclass = bool(_DOCUMENTCLASS_RE.search(prefix))
        conventional_score = _CONVENTIONAL_ROOTS.get(path.name.casefold(), 0)
        if (
            relative != selected_root
            and not has_documentclass
            and not conventional_score
        ):
            continue
        score = 100 if relative == selected_root else 0
        if has_documentclass:
            score += 40
        score += conventional_score
        ranked.append((-score, len(PurePosixPath(relative).parts), relative))
    ranked.sort()
    return tuple(relative for _, _, relative in ranked)


def _copy_reachable_files(files: Mapping[str, Path], destination: Path) -> None:
    for raw_relative, source in files.items():
        relative = _confined_relative_path(raw_relative)
        output = destination / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as source_handle, output.open("xb") as target_handle:
            shutil.copyfileobj(source_handle, target_handle, length=64 * 1024)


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


# Future hostile-source support belongs at this runner boundary and requires a
# disposable filesystem and identity, network isolation, and aggregate scratch
# and process-resource quotas. Per-process POSIX limits do not provide those.


def _terminate_process_group(
    process: subprocess.Popen[bytes], grace_seconds: float
) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    process.wait()


def _read_bounded_output(path: Path, max_bytes: int) -> str:
    try:
        with path.open("rb") as handle:
            payload = handle.read(max_bytes + 1)
    except OSError:
        return ""
    truncated = len(payload) > max_bytes
    text = payload[:max_bytes].decode("utf-8", errors="replace")
    return f"{text}\n[output truncated]" if truncated else text


def _default_runner(
    *,
    args: Sequence[str],
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: float,
    termination_grace_seconds: float,
    limits: AuxResourceLimits,
    max_output_bytes: int,
) -> AuxProcessOutcome:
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
            )
        try:
            return_code = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            _terminate_process_group(process, termination_grace_seconds)
            output.flush()
            return AuxProcessOutcome(
                return_code=None,
                timed_out=True,
                diagnostic=_read_bounded_output(output_path, max_output_bytes),
            )
    resource_limit = None
    if return_code < 0:
        resource_limit = f"signal_{-return_code}"
    return AuxProcessOutcome(
        return_code=return_code,
        timed_out=False,
        diagnostic=_read_bounded_output(output_path, max_output_bytes),
        resource_limit=resource_limit,
    )


def _parse_aux_files(
    workspace: Path,
    policy: RestrictedAuxCompilerPolicy,
) -> tuple[dict[str, str], dict[str, str]]:
    aux_files = sorted(workspace.rglob("*.aux"), key=lambda path: path.as_posix())
    if len(aux_files) > policy.max_aux_files:
        raise ValueError("AUX output exceeds the file-count limit")
    labels: dict[str, str] = {}
    bibliography: dict[str, str] = {}
    for aux_file in aux_files:
        if aux_file.is_symlink():
            raise ValueError("AUX output contains a symbolic link")
        resolved = aux_file.resolve()
        if not resolved.is_relative_to(workspace.resolve()):
            raise ValueError("AUX output escaped the private workspace")
        if aux_file.stat().st_size > policy.max_aux_file_bytes:
            raise ValueError("AUX output exceeds the per-file byte limit")
        text = aux_file.read_text(encoding="utf-8", errors="replace")
        for match in _NEWLABEL_RE.finditer(text):
            raw_label, raw_number = match.groups()
            if len(raw_label) > 256 or len(raw_number) > 128:
                continue
            label = normalize_reference_label_canonical(raw_label)
            number = normalize_reference_label_canonical(raw_number)
            if label and number:
                labels.setdefault(label, number)
        for match in _BIBCITE_RE.finditer(text):
            key, marker = (part.strip() for part in match.groups())
            if key and marker and len(key) <= 256 and len(marker) <= 128:
                bibliography.setdefault(key, marker)
    return labels, bibliography


def _sanitize_diagnostic(text: str, workspace: Path, limit: int) -> str:
    printable = "".join(
        char if char in {"\n", "\t"} or char.isprintable() else "?" for char in text
    )
    redacted = printable.replace(str(workspace), "<workspace>")
    return redacted[:limit]


class RestrictedAuxCompiler:
    """Best-effort trusted-source compiler; not an adversarial-input sandbox."""

    def __init__(
        self,
        *,
        policy: RestrictedAuxCompilerPolicy | None = None,
        runner: AuxProcessRunner | None = None,
        compiler_identity: str = "texlive-unpinned",
        require_unprivileged: bool = True,
        cache: dict[str, AuxCompilationResult] | None = None,
    ) -> None:
        self.policy = policy or RestrictedAuxCompilerPolicy()
        self.runner = runner or _default_runner
        self.compiler_identity = compiler_identity
        self.require_unprivileged = require_unprivileged
        self.cache = cache if cache is not None else {}

    def _cache_key(
        self, compilation_input: AuxCompilationInput, roots: tuple[str, ...]
    ) -> str:
        digest = hashlib.sha256()
        for value in (
            compilation_input.source_tree_hash,
            "\0".join(roots),
            self.compiler_identity,
            self.policy.policy_version,
            self.policy.aux_parser_version,
        ):
            digest.update(value.encode("utf-8"))
            digest.update(b"\0")
        return digest.hexdigest()

    def compile(self, compilation_input: AuxCompilationInput) -> AuxCompilationResult:
        """Attempt bounded draft compilation and return structural-safe enrichment."""

        if self.require_unprivileged and hasattr(os, "geteuid") and os.geteuid() == 0:
            return AuxCompilationResult(
                status="unavailable",
                diagnostics=(
                    TexSourceDiagnostic(
                        code="aux_runner_privileged",
                        message="local AUX runner refuses a privileged process identity",
                    ),
                ),
                metadata=self._metadata((), (), None, 0, cache_hit=False),
            )
        try:
            _, files = _validate_compilation_input(compilation_input)
        except ValueError as exc:
            return AuxCompilationResult(
                status="failed",
                had_errors=True,
                diagnostics=(
                    TexSourceDiagnostic(
                        code="aux_input_invalid",
                        message=str(exc),
                        severity="error",
                    ),
                ),
                metadata=self._metadata((), (), None, 0, cache_hit=False),
            )

        roots = _rank_roots(compilation_input.selected_root, files)[
            : self.policy.max_roots
        ]
        cache_key = self._cache_key(compilation_input, roots)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return AuxCompilationResult(
                status=cached.status,
                label_to_display_number=dict(cached.label_to_display_number),
                bibliography_key_to_marker=dict(cached.bibliography_key_to_marker),
                had_errors=cached.had_errors,
                diagnostics=cached.diagnostics,
                metadata={**cached.metadata, "cache_hit": True},
            )

        started = time.monotonic()
        attempts: list[AuxAttemptRecord] = []
        attempted_engines: list[str] = []
        missing_executable_count = 0
        parse_failure = False
        for root in roots:
            for engine in self.policy.engines:
                attempted_engines.append(engine)
                attempt_started = time.monotonic()
                with tempfile.TemporaryDirectory(prefix="math_reader_aux_") as raw_tmp:
                    workspace = Path(raw_tmp).resolve()
                    source_workspace = workspace / "source"
                    source_workspace.mkdir(mode=0o700)
                    _copy_reachable_files(files, source_workspace)
                    relative_root = _confined_relative_path(root)
                    target = source_workspace / relative_root
                    environment = _safe_environment(workspace)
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
                        environment=environment,
                        timeout_seconds=self.policy.timeout_seconds,
                        termination_grace_seconds=self.policy.termination_grace_seconds,
                        limits=self.policy.resources,
                        max_output_bytes=self.policy.resources.output_file_bytes,
                    )
                    if outcome.return_code is None and not outcome.timed_out:
                        missing_executable_count += 1
                    try:
                        labels, bibliography = _parse_aux_files(
                            source_workspace, self.policy
                        )
                    except (OSError, ValueError):
                        labels, bibliography = {}, {}
                        parse_failure = True
                    mappings = bool(labels or bibliography)
                    attempts.append(
                        AuxAttemptRecord(
                            root=root,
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
                                or parse_failure
                            ),
                            metadata=self._metadata(
                                roots,
                                attempts,
                                engine,
                                int((time.monotonic() - started) * 1000),
                                cache_hit=False,
                                cache_key=cache_key,
                            ),
                        )
                        self.cache[cache_key] = result
                        return result

        total_attempts = len(attempts)
        all_missing = total_attempts > 0 and missing_executable_count == total_attempts
        any_timeout = any(attempt.timed_out for attempt in attempts)
        status = (
            "unavailable" if all_missing else "timed_out" if any_timeout else "failed"
        )
        code = (
            "aux_compiler_unavailable"
            if status == "unavailable"
            else "aux_compilation_timed_out"
            if status == "timed_out"
            else "aux_compilation_failed"
        )
        result = AuxCompilationResult(
            status=status,
            had_errors=status != "unavailable" or parse_failure,
            diagnostics=(
                TexSourceDiagnostic(
                    code=code,
                    message="AUX enrichment was unavailable; structural TeX extraction remains usable",
                ),
            ),
            metadata=self._metadata(
                roots,
                attempts,
                None,
                int((time.monotonic() - started) * 1000),
                cache_hit=False,
                cache_key=cache_key,
            ),
        )
        # Stable missing-runtime outcomes are safe to cache.  Failed and timed
        # out runners remain retryable on a later bounded statement run.
        if status == "unavailable":
            self.cache[cache_key] = result
        return result

    def _metadata(
        self,
        roots: Sequence[str],
        attempts: Sequence[AuxAttemptRecord],
        engine: str | None,
        duration_ms: int,
        *,
        cache_hit: bool,
        cache_key: str | None = None,
    ) -> dict[str, object]:
        return {
            "runner_profile": TRUSTED_ARXIV_LOCAL_PROFILE,
            "runner_policy_version": self.policy.policy_version,
            "aux_parser_version": self.policy.aux_parser_version,
            "compiler_identity": self.compiler_identity,
            "network_isolation": "not_enforced_local_profile",
            "selected_roots": list(roots),
            "attempted_engines": [attempt.engine for attempt in attempts],
            "attempt_count": len(attempts),
            "engine": engine,
            "duration_ms": duration_ms,
            "attempts": [asdict(attempt) for attempt in attempts],
            "cache_key": cache_key,
            "cache_hit": cache_hit,
        }


__all__ = [
    "AuxAttemptRecord",
    "AuxProcessOutcome",
    "AuxProcessRunner",
    "AuxResourceLimits",
    "RestrictedAuxCompiler",
    "RestrictedAuxCompilerPolicy",
    "TRUSTED_ARXIV_LOCAL_PROFILE",
]
