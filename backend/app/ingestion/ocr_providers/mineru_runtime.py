"""Discovery and synchronous CLI execution for a trusted MinerU runtime."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory, TemporaryFile
from typing import BinaryIO, Literal

from app.core.config import Settings
from app.settings.application_preferences import MineruOcrPreference
from host_tool_wire import MAX_VERSION_OUTPUT_BYTES
from host_tool_wire.mineru_discovery import MINERU_EXECUTABLE_NAME, discover_mineru


logger = logging.getLogger(__name__)

MINERU_PROVIDER_NAME = MINERU_EXECUTABLE_NAME
MINERU_CONTENT_LIST_VERSION: Literal["v2"] = "v2"
MINERU_TERMINATION_GRACE_SECONDS = 30.0
MINERU_KILL_GRACE_SECONDS = 5.0
MINERU_OUTPUT_TAIL_BYTES = MAX_VERSION_OUTPUT_BYTES


class MineruRuntimeError(RuntimeError):
    """MinerU could not execute or did not produce the required raw outputs."""


class MineruRuntimeTimeoutError(MineruRuntimeError):
    """A MinerU child exceeded its application-owned execution timeout."""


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
    """Configured provider and invocation settings for one runner/provider."""

    preference: MineruOcrPreference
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
        discovered = discover_mineru(context.preference.mineru_path)
        if discovered.executable is None:
            raise MineruRuntimeError(discovered.failure_reason())
        with TemporaryDirectory(prefix="math-reader-mineru-") as temporary_dir:
            job_root = Path(temporary_dir)
            input_path = job_root / "source.pdf"
            output_root = job_root / "output"
            input_path.write_bytes(source_pdf)
            output_root.mkdir()
            argv = (
                discovered.executable,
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
