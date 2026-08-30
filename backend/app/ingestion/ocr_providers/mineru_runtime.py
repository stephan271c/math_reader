"""Discovery and synchronous CLI execution for a trusted MinerU runtime."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import shutil
import signal
from threading import Lock
from tempfile import TemporaryDirectory, TemporaryFile
from typing import BinaryIO, Literal

from app.core.config import Settings
from app.settings.application_preferences import MineruOcrPreference
from host_tool_wire import MAX_VERSION_OUTPUT_BYTES
from host_tool_wire.mineru_discovery import (
    MAX_MINERU_PATH_LENGTH,
    MINERU_EXECUTABLE_NAME,
    MineruDiscoverySource as LocalMineruDiscoverySource,
    MineruProbeOutcome,
    MineruTerminalDiagnostic,
    candidate_plan,
    classify_candidate,
    classify_probe_result,
    diagnostic_reason,
    terminal_diagnostic,
)


logger = logging.getLogger(__name__)

MINERU_PROVIDER_NAME = MINERU_EXECUTABLE_NAME
MINERU_CONTENT_LIST_VERSION: Literal["v2"] = "v2"
MINERU_VERSION_PROBE_TIMEOUT_SECONDS = 5.0
MINERU_TERMINATION_GRACE_SECONDS = 30.0
MINERU_KILL_GRACE_SECONDS = 5.0
MINERU_OUTPUT_TAIL_BYTES = MAX_VERSION_OUTPUT_BYTES


class MineruRuntimeError(RuntimeError):
    """MinerU could not execute or did not produce the required raw outputs."""


class MineruRuntimeTimeoutError(MineruRuntimeError):
    """A MinerU child exceeded its application-owned execution timeout."""


type MineruDiscoverySource = LocalMineruDiscoverySource | Literal["host_agent"]


@dataclass(frozen=True, slots=True)
class AvailableMineruRuntime:
    """A resolved MinerU executable that is ready for worker-owned execution."""

    executable: str
    version: str
    discovery_source: MineruDiscoverySource
    configured_path: str | None = None

    def __post_init__(self) -> None:
        if not self.executable.strip():
            raise ValueError("Available MinerU runtime requires an executable.")
        if not self.version.strip():
            raise ValueError("Available MinerU runtime requires a version.")


@dataclass(frozen=True, slots=True)
class UnavailableMineruRuntime:
    """A safely described operational failure to resolve MinerU at worker boot."""

    reason: str
    discovery_source: MineruDiscoverySource
    configured_path: str | None = None

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise ValueError("Unavailable MinerU runtime requires an error reason.")
        if self.configured_path is not None and not self.configured_path.strip():
            raise ValueError("Configured MinerU path must be nonblank when present.")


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
    output_limited: bool = False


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


def _read_output_tail(output_stream: BinaryIO) -> tuple[str, bool]:
    output_stream.seek(0, os.SEEK_END)
    output_size = output_stream.tell()
    output_stream.seek(max(0, output_size - MINERU_OUTPUT_TAIL_BYTES))
    return (
        _bounded_printable_tail(
            output_stream.read(MINERU_OUTPUT_TAIL_BYTES),
            tail_bytes=MINERU_OUTPUT_TAIL_BYTES,
        ),
        output_size > MINERU_OUTPUT_TAIL_BYTES,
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
        output_tail, output_limited = _read_output_tail(output_stream)
        return _CommandResult(returncode, output_tail, output_limited)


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
            plan = candidate_plan(
                None,
                path_executable=shutil.which(MINERU_PROVIDER_NAME),
            )
        else:
            configured = Path(configured_path)
            plan = candidate_plan(
                configured_path,
                configured_exists=configured.exists(),
                configured_is_file=configured.is_file(),
                configured_is_directory=configured.is_dir(),
            )
        if plan.diagnostic is not None:
            reason = diagnostic_reason(plan.diagnostic)
            if plan.configured_path is not None:
                reason = self._initial_failure_reason(
                    plan.diagnostic, plan.configured_path
                )
            return UnavailableMineruRuntime(
                reason=reason,
                discovery_source=plan.discovery_source,
                configured_path=plan.configured_path,
            )
        return await self._resolve_candidates(
            tuple(Path(candidate) for candidate in plan.candidates),
            source=plan.discovery_source,
            configured_path=plan.configured_path,
            directory_input=plan.directory_input,
        )

    async def _resolve_candidates(
        self,
        candidates: tuple[Path, ...],
        *,
        source: LocalMineruDiscoverySource,
        configured_path: str | None,
        directory_input: bool,
    ) -> MineruRuntime:
        attempts: list[tuple[str, MineruProbeOutcome]] = []
        for candidate in candidates:
            outcome = self._preflight_candidate(candidate)
            if outcome is not None:
                attempts.append((str(candidate), outcome))
                continue

            outcome, version = await self._probe_candidate(str(candidate))
            if version is None:
                attempts.append((str(candidate), outcome))
                if directory_input:
                    continue
                return self._unavailable_from_attempts(
                    attempts,
                    source=source,
                    configured_path=configured_path,
                    directory_input=False,
                )
            assert outcome == "available"
            return AvailableMineruRuntime(
                executable=str(candidate),
                version=version,
                discovery_source=source,
                configured_path=configured_path,
            )

        return self._unavailable_from_attempts(
            attempts,
            source=source,
            configured_path=configured_path,
            directory_input=directory_input,
        )

    @staticmethod
    def _preflight_candidate(candidate: Path) -> MineruProbeOutcome | None:
        exists = candidate.exists()
        return classify_candidate(
            exists=exists,
            is_regular_file=exists and candidate.is_file(),
            is_executable=exists and os.access(candidate, os.X_OK),
        )

    async def _probe_candidate(
        self, executable: str
    ) -> tuple[MineruProbeOutcome, str | None]:
        try:
            result = await _run_process(
                (executable, "--version"),
                timeout_seconds=self.version_timeout_seconds,
                termination_grace_seconds=MINERU_TERMINATION_GRACE_SECONDS,
                kill_grace_seconds=MINERU_KILL_GRACE_SECONDS,
            )
        except MineruRuntimeTimeoutError:
            return "probe_timed_out", None
        except OSError:
            # The launch boundary remains authoritative after the preflight checks:
            # the file may be replaced, unmounted, or otherwise become unusable.
            return "launch_error", None

        return classify_probe_result(
            returncode=result.returncode,
            output=result.output_tail.encode("utf-8"),
            output_limited=result.output_limited,
        )

    @staticmethod
    def _unavailable_from_attempts(
        attempts: list[tuple[str, MineruProbeOutcome]],
        *,
        source: LocalMineruDiscoverySource,
        configured_path: str | None,
        directory_input: bool,
    ) -> UnavailableMineruRuntime:
        diagnostic = terminal_diagnostic(
            [outcome for _candidate, outcome in attempts],
            directory_input=directory_input,
        )
        reason = diagnostic_reason(diagnostic)
        diagnostic_summary = "; ".join(
            f"{MineruExecutableResolver._bounded_path(candidate)!r} ({outcome})"
            for candidate, outcome in attempts
        )
        if diagnostic_summary:
            reason = f"{reason} Candidates: {diagnostic_summary}."

        return UnavailableMineruRuntime(
            reason=reason,
            discovery_source=source,
            configured_path=configured_path,
        )

    @staticmethod
    def _bounded_path(path: str) -> str:
        if len(path) <= MAX_MINERU_PATH_LENGTH:
            return path
        return path[: MAX_MINERU_PATH_LENGTH - 3] + "..."

    @classmethod
    def _initial_failure_reason(
        cls, diagnostic: MineruTerminalDiagnostic, configured_path: str
    ) -> str:
        return (
            f"{diagnostic_reason(diagnostic)} "
            f"Configured path: {cls._bounded_path(configured_path)!r}."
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
