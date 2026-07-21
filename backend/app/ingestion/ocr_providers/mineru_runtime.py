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
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter
from typing import BinaryIO, Literal

from app.core.config import Settings, get_settings
from app.observability.redaction import sanitize_observability_text
from app.settings.ocr import MineruOcrPreference, OcrPreference


logger = logging.getLogger(__name__)

MINERU_PROVIDER_NAME = "mineru"
MINERU_CONTENT_LIST_VERSION: Literal["v2"] = "v2"
MINERU_VERSION_PROBE_TIMEOUT_SECONDS = 5.0
MINERU_TERMINATION_GRACE_SECONDS = 30.0
MINERU_KILL_GRACE_SECONDS = 5.0
MINERU_DIAGNOSTIC_TAIL_BYTES = 4096
_VERSION_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])v?(\d+\.\d+(?:\.\d+)?(?:[-+._]?[A-Za-z0-9]+)*)",
    re.IGNORECASE,
)


class MineruRuntimeError(RuntimeError):
    """MinerU could not execute or did not produce the required raw outputs."""


class MineruRuntimeTimeoutError(MineruRuntimeError):
    """A MinerU child exceeded its application-owned execution timeout."""


type MineruDiscoverySource = Literal["configured", "path"]


@dataclass(frozen=True, slots=True)
class AvailableMineruRuntime:
    """A resolved MinerU executable that is ready for worker-owned execution."""

    executable: str
    version: str
    discovery_source: MineruDiscoverySource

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
    attempted_executable: str | None = None

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise ValueError("Unavailable MinerU runtime requires an error reason.")
        if (
            self.attempted_executable is not None
            and not self.attempted_executable.strip()
        ):
            raise ValueError(
                "Attempted MinerU executable must be nonblank when present."
            )


type MineruRuntime = AvailableMineruRuntime | UnavailableMineruRuntime


@dataclass(frozen=True, slots=True)
class MineruInvocationSettings:
    """Application-owned MinerU defaults; these are not user preferences."""

    method: Literal["auto"] = "auto"
    backend: Literal["hybrid-engine"] = "hybrid-engine"
    effort: Literal["medium"] = "medium"

    def observability_fields(self) -> dict[str, str]:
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
    diagnostic_tail: str


def _safe_tail_text(payload: bytes, *, tail_bytes: int) -> str:
    text = payload[-tail_bytes:].decode("utf-8", errors="replace")
    control_cleaned = "".join(
        character
        if character != "\ufffd"
        and (character in {"\n", "\r", "\t"} or character.isprintable())
        else "?"
        for character in text
    )
    sanitized = sanitize_observability_text(control_cleaned)
    final_tail = sanitized.encode("utf-8")[-tail_bytes:].decode(
        "utf-8", errors="replace"
    )
    return "".join(
        character
        if character != "\ufffd"
        and (character in {"\n", "\r", "\t"} or character.isprintable())
        else "?"
        for character in final_tail
    ).strip()


def _read_diagnostic_tail(output_stream: BinaryIO) -> str:
    output_stream.seek(0, os.SEEK_END)
    output_size = output_stream.tell()
    output_stream.seek(max(0, output_size - MINERU_DIAGNOSTIC_TAIL_BYTES))
    return _safe_tail_text(
        output_stream.read(MINERU_DIAGNOSTIC_TAIL_BYTES),
        tail_bytes=MINERU_DIAGNOSTIC_TAIL_BYTES,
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
            diagnostic_tail=_read_diagnostic_tail(output_stream),
        )


class MineruExecutableResolver:
    """Resolve and validate the executable selected by one boot preference."""

    def __init__(
        self,
        *,
        version_timeout_seconds: float = MINERU_VERSION_PROBE_TIMEOUT_SECONDS,
    ) -> None:
        self.version_timeout_seconds = version_timeout_seconds

    async def resolve(self, preference: MineruOcrPreference) -> MineruRuntime:
        source: MineruDiscoverySource
        if preference.mineru_executable is not None:
            executable = preference.mineru_executable
            source = "configured"
        else:
            source = "path"
            executable = shutil.which(MINERU_PROVIDER_NAME)
            if executable is None:
                return UnavailableMineruRuntime(
                    reason="MinerU executable was not found on PATH.",
                    discovery_source=source,
                )

        try:
            result = await _run_process(
                (executable, "--version"),
                timeout_seconds=self.version_timeout_seconds,
                termination_grace_seconds=MINERU_TERMINATION_GRACE_SECONDS,
                kill_grace_seconds=MINERU_KILL_GRACE_SECONDS,
            )
        except MineruRuntimeTimeoutError:
            return UnavailableMineruRuntime(
                reason="MinerU version probe timed out.",
                discovery_source=source,
                attempted_executable=executable,
            )
        except OSError:
            return UnavailableMineruRuntime(
                reason="MinerU executable could not be started.",
                discovery_source=source,
                attempted_executable=executable,
            )

        if result.returncode != 0:
            return UnavailableMineruRuntime(
                reason="MinerU version probe exited unsuccessfully.",
                discovery_source=source,
                attempted_executable=executable,
            )
        version_match = _VERSION_PATTERN.search(result.diagnostic_tail)
        if version_match is None:
            return UnavailableMineruRuntime(
                reason="MinerU version output was not recognized.",
                discovery_source=source,
                attempted_executable=executable,
            )
        return AvailableMineruRuntime(
            executable=executable,
            version=version_match.group(1),
            discovery_source=source,
        )


_process_readiness_captured = False
_process_mineru_readiness: MineruRuntime | None = None


async def capture_process_mineru_readiness(
    preference: OcrPreference,
    *,
    resolver: MineruExecutableResolver | None = None,
) -> MineruRuntime | None:
    """Resolve active MinerU at most once for this process lifetime."""

    global _process_mineru_readiness, _process_readiness_captured
    if _process_readiness_captured:
        return _process_mineru_readiness
    readiness = (
        None
        if preference.provider != MINERU_PROVIDER_NAME
        else await (resolver or MineruExecutableResolver()).resolve(preference)
    )
    _process_mineru_readiness = readiness
    _process_readiness_captured = True
    return readiness


def get_process_mineru_readiness() -> MineruRuntime | None:
    if not _process_readiness_captured:
        raise RuntimeError("MinerU readiness has not been captured for this process.")
    return _process_mineru_readiness


def clear_process_mineru_readiness_cache() -> None:
    """Reset process readiness for isolated tests."""

    global _process_mineru_readiness, _process_readiness_captured
    _process_mineru_readiness = None
    _process_readiness_captured = False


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
        settings: Settings | None = None,
    ) -> None:
        app_settings = settings or get_settings()
        self._execution_context = context
        self._timeout_seconds = float(app_settings.ocr_task_soft_time_limit_seconds)
        hard_limit_margin = (
            app_settings.ocr_task_time_limit_seconds
            - app_settings.ocr_task_soft_time_limit_seconds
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
            fields = {
                "ocr_provider": MINERU_PROVIDER_NAME,
                **context.invocation.observability_fields(),
                "ocr_provider_version": context.runtime.version,
            }
            started_at = perf_counter()
            logger.info("MinerU execution started.", extra=fields)
            try:
                result = await _run_process(
                    argv,
                    timeout_seconds=self.timeout_seconds,
                    termination_grace_seconds=self.termination_grace_seconds,
                    kill_grace_seconds=self.kill_grace_seconds,
                )
            except asyncio.CancelledError:
                logger.info("MinerU execution cancelled.", extra=fields)
                raise
            except OSError as exc:
                raise MineruRuntimeError(
                    "MinerU executable could not be started."
                ) from exc

            if result.returncode != 0:
                if result.diagnostic_tail:
                    logger.warning(
                        "MinerU execution failed with status %d. Output tail: %s",
                        result.returncode,
                        result.diagnostic_tail,
                        extra=fields,
                    )
                else:
                    logger.warning(
                        "MinerU execution failed with status %d.",
                        result.returncode,
                        extra=fields,
                    )
                raise MineruRuntimeError(
                    f"MinerU exited with status {result.returncode}."
                )

            artifact_root = output_root / input_path.stem / context.invocation.method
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

            output = MineruRawOutput(
                markdown=markdown,
                content_list=content_list,
            )
            logger.info(
                "MinerU execution completed.",
                extra={
                    **fields,
                    "ocr_content_list_version": MINERU_CONTENT_LIST_VERSION,
                    "duration_ms": max(
                        0,
                        round((perf_counter() - started_at) * 1000),
                    ),
                },
            )
            return output
