"""Discovery and synchronous CLI execution for a trusted MinerU runtime."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
from threading import Lock
from tempfile import TemporaryDirectory, TemporaryFile
from typing import BinaryIO, Literal

from app.core.config import Settings
from app.settings.application_preferences import MineruOcrPreference


logger = logging.getLogger(__name__)

MINERU_PROVIDER_NAME = "mineru"
MINERU_CONTENT_LIST_VERSION: Literal["v2"] = "v2"
MINERU_VERSION_PROBE_TIMEOUT_SECONDS = 5.0
MINERU_TERMINATION_GRACE_SECONDS = 30.0
MINERU_KILL_GRACE_SECONDS = 5.0
MINERU_OUTPUT_TAIL_BYTES = 4096
_VERSION_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])v?(\d+\.\d+(?:\.\d+)?(?:[-+._]?[A-Za-z0-9]+)*)",
    re.IGNORECASE,
)


class MineruRuntimeError(RuntimeError):
    """MinerU could not execute or did not produce the required raw outputs."""


class MineruRuntimeTimeoutError(MineruRuntimeError):
    """A MinerU child exceeded its application-owned execution timeout."""


type MineruDiscoverySource = Literal["configured", "path", "host_agent"]
type MineruCandidateFailure = Literal[
    "missing",
    "not_regular_file",
    "not_executable",
    "probe_timeout",
    "probe_nonzero",
    "probe_malformed_output",
    "launch_error",
]
type MineruResolutionFailure = Literal[
    "path_not_found",
    "configured_path_missing",
    "configured_path_unsupported",
    "candidate_not_executable",
    "no_supported_candidate",
    "probe_timeout",
    "probe_nonzero",
    "probe_malformed_output",
    "launch_error",
]

_SUPPORTED_DIRECTORY_LAYOUTS = (
    Path(".venv/bin/mineru"),
    Path("venv/bin/mineru"),
    Path("bin/mineru"),
)


@dataclass(frozen=True, slots=True)
class MineruCandidateDiagnostic:
    """One bounded executable candidate rejected during runtime resolution."""

    executable: str
    failure: MineruCandidateFailure
    returncode: int | None = None

    def __post_init__(self) -> None:
        if not self.executable.strip():
            raise ValueError("MinerU candidate diagnostic requires an executable.")
        if self.failure == "probe_nonzero" and self.returncode is None:
            raise ValueError(
                "A nonzero MinerU probe diagnostic requires a return code."
            )
        if self.failure != "probe_nonzero" and self.returncode is not None:
            raise ValueError("Only a nonzero MinerU probe may retain a return code.")


@dataclass(frozen=True, slots=True)
class AvailableMineruRuntime:
    """A resolved MinerU executable that is ready for worker-owned execution."""

    executable: str
    version: str
    discovery_source: MineruDiscoverySource
    configured_path: str | None = None
    candidate_diagnostics: tuple[MineruCandidateDiagnostic, ...] = ()

    def __post_init__(self) -> None:
        if not self.executable.strip():
            raise ValueError("Available MinerU runtime requires an executable.")
        if not self.version.strip():
            raise ValueError("Available MinerU runtime requires a version.")

    @property
    def attempted_executables(self) -> tuple[str, ...]:
        """Return higher-precedence candidates rejected before resolution."""

        return tuple(item.executable for item in self.candidate_diagnostics)


@dataclass(frozen=True, slots=True)
class UnavailableMineruRuntime:
    """A safely described operational failure to resolve MinerU at worker boot."""

    reason: str
    discovery_source: MineruDiscoverySource
    failure: MineruResolutionFailure | None = None
    configured_path: str | None = None
    candidate_diagnostics: tuple[MineruCandidateDiagnostic, ...] = ()

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise ValueError("Unavailable MinerU runtime requires an error reason.")
        if self.configured_path is not None and not self.configured_path.strip():
            raise ValueError("Configured MinerU path must be nonblank when present.")

    @property
    def attempted_executables(self) -> tuple[str, ...]:
        """Return the bounded candidates considered for this resolution."""

        return tuple(item.executable for item in self.candidate_diagnostics)

    @property
    def attempted_executable(self) -> str | None:
        """Retain the previous single-attempt view for diagnostic consumers."""

        if not self.candidate_diagnostics:
            return None
        return self.candidate_diagnostics[-1].executable


type MineruRuntime = AvailableMineruRuntime | UnavailableMineruRuntime


@dataclass(frozen=True, slots=True)
class MineruInvocationSettings:
    """Application-owned MinerU defaults; these are not user preferences."""

    method: Literal["auto"] = "auto"
    backend: Literal["hybrid-engine"] = "hybrid-engine"
    effort: Literal["medium"] = "medium"

    def diagnostic_fields(self) -> dict[str, str]:
        return {
            "ocr_method": self.method,
            "ocr_backend": self.backend,
            "ocr_effort": self.effort,
        }


@dataclass(frozen=True, slots=True)
class MineruExecutionContext:
    """Immutable ready runtime and invocation settings for one runner/provider."""

    runtime: AvailableMineruRuntime
    invocation: MineruInvocationSettings = MineruInvocationSettings()


@dataclass(frozen=True, slots=True)
class MineruRawOutput:
    markdown: str
    content_list: object


@dataclass(frozen=True, slots=True)
class _CommandResult:
    returncode: int
    output_tail: str


def _bounded_printable_tail(payload: bytes, *, tail_bytes: int) -> str:
    text = payload[-tail_bytes:].decode("utf-8", errors="replace")
    cleaned = "".join(
        character
        if character != "\ufffd"
        and (character in {"\n", "\r", "\t"} or character.isprintable())
        else "?"
        for character in text
    )
    bounded = cleaned.encode("utf-8")[-tail_bytes:].decode("utf-8", errors="replace")
    return "".join(
        character
        if character != "\ufffd"
        and (character in {"\n", "\r", "\t"} or character.isprintable())
        else "?"
        for character in bounded
    ).strip()


def _read_output_tail(output_stream: BinaryIO) -> str:
    output_stream.seek(0, os.SEEK_END)
    output_size = output_stream.tell()
    output_stream.seek(max(0, output_size - MINERU_OUTPUT_TAIL_BYTES))
    return _bounded_printable_tail(
        output_stream.read(MINERU_OUTPUT_TAIL_BYTES),
        tail_bytes=MINERU_OUTPUT_TAIL_BYTES,
    )


async def _wait_bounded(process: asyncio.subprocess.Process, timeout: float) -> bool:
    try:
        async with asyncio.timeout(timeout):
            await process.wait()
    except TimeoutError:
        return False
    return True


async def _terminate_and_reap(
    process: asyncio.subprocess.Process,
    *,
    termination_grace_seconds: float,
    kill_grace_seconds: float,
) -> None:
    if process.returncode is not None:
        await process.wait()
        return

    # Math Reader deliberately owns only the launched CLI. MinerU 3.4 starts and
    # owns a separate-session local API: terminating the CLI propagates EOF to it,
    # but cold model initialization can delay MinerU-owned GPU teardown after the
    # CLI has been reaped. SIGTERM therefore gets a generous window so downstream
    # children can close cleanly; SIGKILL is uncatchable, so its reap window only
    # needs to cover kernel teardown, not graceful shutdown.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass

    if await _wait_bounded(process, termination_grace_seconds):
        return

    if process.returncode is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if not await _wait_bounded(process, kill_grace_seconds):
        raise MineruRuntimeError("MinerU process could not be reaped after SIGKILL.")


async def _settle_process(
    process: asyncio.subprocess.Process,
    *,
    termination_grace_seconds: float,
    kill_grace_seconds: float,
) -> None:
    cleanup = asyncio.create_task(
        _terminate_and_reap(
            process,
            termination_grace_seconds=termination_grace_seconds,
            kill_grace_seconds=kill_grace_seconds,
        )
    )
    while not cleanup.done():
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            continue
    cleanup.result()


async def _run_process(
    argv: tuple[str, ...],
    *,
    timeout_seconds: float,
    termination_grace_seconds: float,
    kill_grace_seconds: float,
) -> _CommandResult:
    with TemporaryFile() as output_stream:
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdout=output_stream,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            async with asyncio.timeout(timeout_seconds):
                returncode = await process.wait()
        except BaseException as exc:
            await _settle_process(
                process,
                termination_grace_seconds=termination_grace_seconds,
                kill_grace_seconds=kill_grace_seconds,
            )
            if isinstance(exc, TimeoutError):
                raise MineruRuntimeTimeoutError(
                    f"MinerU execution exceeded {timeout_seconds:g} seconds."
                ) from exc
            raise
        return _CommandResult(
            returncode=returncode,
            output_tail=_read_output_tail(output_stream),
        )


class MineruExecutableResolver:
    """Resolve a bounded MinerU layout and validate its exact executable."""

    def __init__(
        self,
        *,
        version_timeout_seconds: float = MINERU_VERSION_PROBE_TIMEOUT_SECONDS,
    ) -> None:
        self.version_timeout_seconds = version_timeout_seconds

    async def resolve(self, preference: MineruOcrPreference) -> MineruRuntime:
        configured_path = preference.mineru_path
        if configured_path is None:
            executable = shutil.which(MINERU_PROVIDER_NAME)
            if executable is None:
                return UnavailableMineruRuntime(
                    reason="MinerU executable was not found on PATH.",
                    discovery_source="path",
                    failure="path_not_found",
                )
            return await self._resolve_candidates(
                (Path(executable),),
                source="path",
                configured_path=None,
                directory_input=False,
            )

        configured = Path(configured_path)
        if configured.is_file():
            return await self._resolve_candidates(
                (configured,),
                source="configured",
                configured_path=configured_path,
                directory_input=False,
            )
        if configured.is_dir():
            return await self._resolve_candidates(
                tuple(configured / layout for layout in _SUPPORTED_DIRECTORY_LAYOUTS),
                source="configured",
                configured_path=configured_path,
                directory_input=True,
            )
        if not configured.exists():
            return UnavailableMineruRuntime(
                reason=f"Configured MinerU path does not exist: {configured_path!r}.",
                discovery_source="configured",
                failure="configured_path_missing",
                configured_path=configured_path,
            )
        return UnavailableMineruRuntime(
            reason=(
                "Configured MinerU path is neither a regular file nor a directory: "
                f"{configured_path!r}."
            ),
            discovery_source="configured",
            failure="configured_path_unsupported",
            configured_path=configured_path,
        )

    async def _resolve_candidates(
        self,
        candidates: tuple[Path, ...],
        *,
        source: MineruDiscoverySource,
        configured_path: str | None,
        directory_input: bool,
    ) -> MineruRuntime:
        diagnostics: list[MineruCandidateDiagnostic] = []
        for candidate in candidates:
            diagnostic = self._preflight_candidate(candidate)
            if diagnostic is not None:
                diagnostics.append(diagnostic)
                continue

            version, diagnostic = await self._probe_candidate(str(candidate))
            if diagnostic is not None:
                diagnostics.append(diagnostic)
                if directory_input:
                    continue
                return self._unavailable_from_diagnostics(
                    diagnostics,
                    source=source,
                    configured_path=configured_path,
                    directory_input=False,
                )
            assert version is not None
            return AvailableMineruRuntime(
                executable=str(candidate),
                version=version,
                discovery_source=source,
                configured_path=configured_path,
                candidate_diagnostics=tuple(diagnostics),
            )

        return self._unavailable_from_diagnostics(
            diagnostics,
            source=source,
            configured_path=configured_path,
            directory_input=directory_input,
        )

    @staticmethod
    def _preflight_candidate(candidate: Path) -> MineruCandidateDiagnostic | None:
        executable = str(candidate)
        if not candidate.exists():
            return MineruCandidateDiagnostic(executable, "missing")
        if not candidate.is_file():
            return MineruCandidateDiagnostic(executable, "not_regular_file")
        if not os.access(candidate, os.X_OK):
            return MineruCandidateDiagnostic(executable, "not_executable")
        return None

    async def _probe_candidate(
        self, executable: str
    ) -> tuple[str | None, MineruCandidateDiagnostic | None]:
        try:
            result = await _run_process(
                (executable, "--version"),
                timeout_seconds=self.version_timeout_seconds,
                termination_grace_seconds=MINERU_TERMINATION_GRACE_SECONDS,
                kill_grace_seconds=MINERU_KILL_GRACE_SECONDS,
            )
        except MineruRuntimeTimeoutError:
            return None, MineruCandidateDiagnostic(executable, "probe_timeout")
        except OSError:
            # The launch boundary remains authoritative after the preflight checks:
            # the file may be replaced, unmounted, or otherwise become unusable.
            return None, MineruCandidateDiagnostic(executable, "launch_error")

        if result.returncode != 0:
            return None, MineruCandidateDiagnostic(
                executable,
                "probe_nonzero",
                returncode=result.returncode,
            )
        version_match = _VERSION_PATTERN.search(result.output_tail)
        if version_match is None:
            return None, MineruCandidateDiagnostic(
                executable,
                "probe_malformed_output",
            )
        return version_match.group(1), None

    @staticmethod
    def _unavailable_from_diagnostics(
        diagnostics: list[MineruCandidateDiagnostic],
        *,
        source: MineruDiscoverySource,
        configured_path: str | None,
        directory_input: bool,
    ) -> UnavailableMineruRuntime:
        probe_failures: dict[
            MineruCandidateFailure, tuple[MineruResolutionFailure, str]
        ] = {
            "probe_timeout": (
                "probe_timeout",
                "MinerU version probe timed out.",
            ),
            "probe_nonzero": (
                "probe_nonzero",
                "MinerU version probe exited unsuccessfully.",
            ),
            "probe_malformed_output": (
                "probe_malformed_output",
                "MinerU version output was not recognized.",
            ),
            "launch_error": (
                "launch_error",
                "MinerU executable could not be launched.",
            ),
        }
        first_probe_failure = next(
            (
                diagnostic
                for diagnostic in diagnostics
                if diagnostic.failure in probe_failures
            ),
            None,
        )
        if first_probe_failure is not None:
            failure, reason = probe_failures[first_probe_failure.failure]
        elif any(item.failure == "not_executable" for item in diagnostics):
            failure = "candidate_not_executable"
            reason = "A supported MinerU candidate is not executable."
        elif directory_input:
            failure = "no_supported_candidate"
            reason = (
                "Configured MinerU directory has no supported regular executable "
                "candidate."
            )
        else:
            failure = "configured_path_unsupported"
            reason = "MinerU executable is not a regular file."

        diagnostic_summary = "; ".join(
            (
                f"{item.executable!r} ({item.failure}, status={item.returncode})"
                if item.returncode is not None
                else f"{item.executable!r} ({item.failure})"
            )
            for item in diagnostics
        )
        if diagnostic_summary:
            reason = f"{reason} Candidates: {diagnostic_summary}."

        return UnavailableMineruRuntime(
            reason=reason,
            discovery_source=source,
            failure=failure,
            configured_path=configured_path,
            candidate_diagnostics=tuple(diagnostics),
        )


class MineruProcessState:
    """Own the at-most-once MinerU readiness snapshot for one OS process."""

    __slots__ = ("_capture_lock", "_captured", "_readiness")

    def __init__(self) -> None:
        self._capture_lock = Lock()
        self._captured = False
        self._readiness: MineruRuntime | None = None

    @property
    def captured(self) -> bool:
        with self._capture_lock:
            return self._captured

    def capture(self, readiness: MineruRuntime | None) -> MineruRuntime | None:
        """Store readiness once, retaining the first typed outcome thereafter."""

        with self._capture_lock:
            if self._captured:
                return self._readiness
            self._readiness = readiness
            self._captured = True
            return readiness

    def readiness(self) -> MineruRuntime | None:
        """Read the captured boot outcome or fail before provider composition."""

        with self._capture_lock:
            if not self._captured:
                raise RuntimeError(
                    "MinerU readiness has not been captured for this process."
                )
            return self._readiness


class MineruRawRunner:
    """Run one MinerU child while owning its process and temporary outputs."""

    __slots__ = (
        "_execution_context",
        "_kill_grace_seconds",
        "_termination_grace_seconds",
        "_timeout_seconds",
    )

    _execution_context: MineruExecutionContext
    _timeout_seconds: float
    _termination_grace_seconds: float
    _kill_grace_seconds: float

    def __init__(
        self,
        context: MineruExecutionContext,
        *,
        settings: Settings,
    ) -> None:
        self._execution_context = context
        self._timeout_seconds = float(settings.ocr_task_soft_time_limit_seconds)
        hard_limit_margin = (
            settings.ocr_task_time_limit_seconds
            - settings.ocr_task_soft_time_limit_seconds
        )
        # The hard-limit margin is one shared cleanup budget. Reserve a bounded
        # reap window after SIGKILL, then give SIGTERM the remaining time.
        self._kill_grace_seconds = min(
            MINERU_KILL_GRACE_SECONDS,
            hard_limit_margin / 2,
        )
        self._termination_grace_seconds = min(
            MINERU_TERMINATION_GRACE_SECONDS,
            hard_limit_margin - self._kill_grace_seconds,
        )

    @property
    def execution_context(self) -> MineruExecutionContext:
        return self._execution_context

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    @property
    def termination_grace_seconds(self) -> float:
        return self._termination_grace_seconds

    @property
    def kill_grace_seconds(self) -> float:
        return self._kill_grace_seconds

    async def run_pdf(self, source_pdf: bytes) -> MineruRawOutput:
        context = self.execution_context
        with TemporaryDirectory(prefix="math-reader-mineru-") as temporary_dir:
            job_root = Path(temporary_dir)
            input_path = job_root / "source.pdf"
            output_root = job_root / "output"
            input_path.write_bytes(source_pdf)
            output_root.mkdir()
            argv = (
                context.runtime.executable,
                "-p",
                str(input_path),
                "-o",
                str(output_root),
                "-m",
                context.invocation.method,
                "-b",
                context.invocation.backend,
                "--effort",
                context.invocation.effort,
            )
            try:
                result = await _run_process(
                    argv,
                    timeout_seconds=self.timeout_seconds,
                    termination_grace_seconds=self.termination_grace_seconds,
                    kill_grace_seconds=self.kill_grace_seconds,
                )
            except asyncio.CancelledError:
                logger.info(
                    "MinerU execution cancelled.",
                    extra={
                        "ocr_provider": MINERU_PROVIDER_NAME,
                        **context.invocation.diagnostic_fields(),
                        "ocr_provider_version": context.runtime.version,
                    },
                )
                raise
            except OSError as exc:
                raise MineruRuntimeError(
                    "MinerU executable could not be started."
                ) from exc

            if result.returncode != 0:
                fields = {
                    "ocr_provider": MINERU_PROVIDER_NAME,
                    **context.invocation.diagnostic_fields(),
                    "ocr_provider_version": context.runtime.version,
                }
                # Provider output can contain document text or echoed credentials.
                # Keep it out of both structured diagnostics and ordinary logs.
                logger.warning(
                    "MinerU execution failed with status %d.",
                    result.returncode,
                    extra=fields,
                )
                raise MineruRuntimeError(
                    f"MinerU exited with status {result.returncode}."
                )

            artifact_root = output_root / input_path.stem / "hybrid_auto"
            try:
                markdown = (artifact_root / "source.md").read_text(encoding="utf-8")
                content_list = json.loads(
                    (artifact_root / "source_content_list_v2.json").read_text(
                        encoding="utf-8"
                    )
                )
            except OSError as exc:
                raise MineruRuntimeError(
                    "MinerU did not produce its expected output files."
                ) from exc
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise MineruRuntimeError("MinerU produced malformed output.") from exc

            return MineruRawOutput(
                markdown=markdown,
                content_list=content_list,
            )
