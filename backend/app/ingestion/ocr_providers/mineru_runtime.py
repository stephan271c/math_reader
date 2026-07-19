"""Discovery and scoped CLI execution for an externally owned MinerU runtime."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal

from app.core.config import Settings, get_settings
from app.settings.ocr import MineruRuntimeStatus, OcrPreference


logger = logging.getLogger(__name__)

MINERU_PROVIDER_NAME = "mineru"
MINERU_VERSION_PROBE_TIMEOUT_SECONDS = 5.0
MINERU_DIAGNOSTIC_TAIL_BYTES = 4096
MINERU_TERMINATION_GRACE_SECONDS = 5.0
MINERU_DRAIN_CANCELLATION_GRACE_SECONDS = 0.1
MINERU_FINAL_CANCELLATION_WAIT_SECONDS = 0.05
_WINDOWS_CREATE_NEW_PROCESS_GROUP = 0x00000200
_VERSION_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])v?(\d+\.\d+(?:\.\d+)?(?:[-+._]?[A-Za-z0-9]+)*)",
    re.IGNORECASE,
)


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

    def observability_fields(self) -> dict[str, str]:
        return {
            "ocr_provider": MINERU_PROVIDER_NAME,
            "ocr_method": self.method,
            "ocr_backend": self.backend,
            "ocr_effort": self.effort,
        }


@dataclass(frozen=True, slots=True)
class MineruRawOutputMetadata:
    provider: Literal["mineru"]
    version: str
    method: Literal["auto"]
    backend: Literal["hybrid-engine"]
    effort: Literal["medium"]
    content_list_version: Literal["v1", "v2"]

    def observability_fields(self) -> dict[str, str]:
        return {
            "ocr_provider": self.provider,
            "ocr_provider_version": self.version,
            "ocr_method": self.method,
            "ocr_backend": self.backend,
            "ocr_effort": self.effort,
            "ocr_content_list_version": self.content_list_version,
        }


class MineruRawOutputDescriptor:
    """Paths that remain valid only while the runner's context is open."""

    __slots__ = ("_content_list_path", "_is_open", "_markdown_path", "metadata")

    def __init__(
        self,
        *,
        markdown_path: Path,
        content_list_path: Path,
        metadata: MineruRawOutputMetadata,
    ) -> None:
        self._markdown_path = markdown_path
        self._content_list_path = content_list_path
        self.metadata = metadata
        self._is_open = True

    @property
    def markdown_path(self) -> Path:
        self._require_open()
        return self._markdown_path

    @property
    def content_list_path(self) -> Path:
        self._require_open()
        return self._content_list_path

    def close(self) -> None:
        self._is_open = False

    def _require_open(self) -> None:
        if not self._is_open:
            raise RuntimeError("MinerU raw output is no longer in its owning scope.")


@dataclass(frozen=True, slots=True)
class _CompletedProcess:
    returncode: int
    stdout_tail: str
    stderr_tail: str

    @property
    def diagnostic_tail(self) -> str:
        return self.stderr_tail or self.stdout_tail


class _TailBuffer:
    """Retain a bounded tail while continuing to drain the complete stream."""

    __slots__ = ("_buffer", "_limit")

    def __init__(self, limit: int) -> None:
        self._buffer = bytearray()
        self._limit = limit

    def append(self, chunk: bytes) -> None:
        if self._limit == 0:
            return
        self._buffer.extend(chunk)
        overflow = len(self._buffer) - self._limit
        if overflow > 0:
            del self._buffer[:overflow]

    def safe_text(self) -> str:
        text = self._buffer.decode("utf-8", errors="replace")
        return "".join(
            character
            if character in {"\n", "\r", "\t"} or character.isprintable()
            else "?"
            for character in text
        ).strip()


def _safe_backend_detail(exc: OSError | ValueError) -> str:
    tail = _TailBuffer(MINERU_DIAGNOSTIC_TAIL_BYTES)
    tail.append(str(exc).encode("utf-8", errors="replace"))
    detail = tail.safe_text()
    printable_detail = "".join(
        character if character.isprintable() else "?" for character in detail
    )
    return printable_detail or type(exc).__name__


async def _drain_stream(
    stream: asyncio.StreamReader | None,
    *,
    tail_bytes: int,
) -> str:
    tail = _TailBuffer(tail_bytes)
    if stream is None:
        return ""
    try:
        while chunk := await stream.read(64 * 1024):
            tail.append(chunk)
    except asyncio.CancelledError:
        # The direct child can exit while a descendant still holds this pipe open.
        # Preserve the bounded tail when its owner cancels the post-exit drain.
        pass
    return tail.safe_text()


async def _settle_drain_tasks(
    tasks: tuple[asyncio.Task[str], asyncio.Task[str]],
    *,
    timeout_seconds: float,
) -> tuple[str, str]:
    try:
        _, pending = await asyncio.wait(
            tasks,
            timeout=max(0.0, timeout_seconds),
        )
    except asyncio.CancelledError:
        await _shield_cancel_and_collect_drain_tasks(tasks, timeout_seconds)
        raise

    if not pending:
        return tasks[0].result(), tasks[1].result()

    return await _shield_cancel_and_collect_drain_tasks(tasks, timeout_seconds)


async def _cancel_and_collect_drain_tasks(
    tasks: tuple[asyncio.Task[str], asyncio.Task[str]],
) -> tuple[str, str]:
    for task in tasks:
        task.cancel()
    _, pending = await asyncio.wait(
        tasks,
        timeout=MINERU_DRAIN_CANCELLATION_GRACE_SECONDS,
    )
    if pending:
        for task in pending:
            task.cancel()
        await asyncio.wait(
            pending,
            timeout=MINERU_FINAL_CANCELLATION_WAIT_SECONDS,
        )

    return tuple(
        task.result() if task.done() and not task.cancelled() else "" for task in tasks
    )  # type: ignore[return-value]


async def _shield_cancel_and_collect_drain_tasks(
    tasks: tuple[asyncio.Task[str], asyncio.Task[str]],
    timeout_seconds: float,
) -> tuple[str, str]:
    del timeout_seconds
    settlement = asyncio.create_task(_cancel_and_collect_drain_tasks(tasks))

    try:
        return await asyncio.shield(settlement)
    except asyncio.CancelledError:
        await asyncio.shield(settlement)
        raise


async def _wait_bounded(process: asyncio.subprocess.Process, timeout: float) -> bool:
    try:
        async with asyncio.timeout(timeout):
            await process.wait()
    except TimeoutError:
        return False
    return True


async def _terminate_windows_tree(pid: int, timeout: float) -> bool:
    try:
        taskkill = await asyncio.create_subprocess_exec(
            "taskkill",
            "/PID",
            str(pid),
            "/T",
            "/F",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except (OSError, ValueError):
        return False

    if await _wait_bounded(taskkill, timeout):
        return taskkill.returncode == 0

    try:
        taskkill.kill()
    except ProcessLookupError:
        pass
    await _wait_bounded(taskkill, timeout)
    return False


async def _terminate_and_reap(
    process: asyncio.subprocess.Process,
    *,
    platform: str,
    grace_seconds: float,
) -> None:
    if process.returncode is not None:
        await _wait_bounded(process, grace_seconds)
        return

    if platform == "nt":
        tree_terminated = await _terminate_windows_tree(process.pid, grace_seconds)
        if tree_terminated and await _wait_bounded(process, grace_seconds):
            return
        try:
            process.terminate()
        except ProcessLookupError:
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    if await _wait_bounded(process, grace_seconds):
        return

    if platform == "nt":
        try:
            process.kill()
        except ProcessLookupError:
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    await _wait_bounded(process, grace_seconds)


async def _settle_after_interruption(
    process: asyncio.subprocess.Process,
    *,
    platform: str,
    grace_seconds: float,
) -> None:
    settlement = asyncio.create_task(
        _terminate_and_reap(
            process,
            platform=platform,
            grace_seconds=grace_seconds,
        )
    )
    try:
        await asyncio.shield(settlement)
    except asyncio.CancelledError:
        await asyncio.shield(settlement)
        raise


async def _run_process(
    argv: tuple[str, ...],
    *,
    timeout_seconds: float,
    termination_grace_seconds: float,
    platform: str,
    diagnostic_tail_bytes: int = MINERU_DIAGNOSTIC_TAIL_BYTES,
) -> _CompletedProcess:
    if platform == "nt":
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=_WINDOWS_CREATE_NEW_PROCESS_GROUP,
        )
    else:
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    stdout_task = asyncio.create_task(
        _drain_stream(process.stdout, tail_bytes=diagnostic_tail_bytes)
    )
    stderr_task = asyncio.create_task(
        _drain_stream(process.stderr, tail_bytes=diagnostic_tail_bytes)
    )
    drain_tasks = (stdout_task, stderr_task)
    try:
        try:
            async with asyncio.timeout(timeout_seconds):
                returncode = await process.wait()
        except TimeoutError as exc:
            await _settle_after_interruption(
                process,
                platform=platform,
                grace_seconds=termination_grace_seconds,
            )
            raise MineruRuntimeTimeoutError(
                f"MinerU execution exceeded {timeout_seconds:g} seconds."
            ) from exc
        except asyncio.CancelledError:
            await _settle_after_interruption(
                process,
                platform=platform,
                grace_seconds=termination_grace_seconds,
            )
            raise
        except BaseException:
            await _settle_after_interruption(
                process,
                platform=platform,
                grace_seconds=termination_grace_seconds,
            )
            raise
    finally:
        stdout_tail, stderr_tail = await _settle_drain_tasks(
            drain_tasks,
            timeout_seconds=min(termination_grace_seconds, timeout_seconds),
        )

    return _CompletedProcess(
        returncode=returncode,
        stdout_tail=stdout_tail,
        stderr_tail=stderr_tail,
    )


class MineruExecutableResolver:
    """Resolve and validate the executable selected by one boot preference."""

    def __init__(
        self,
        *,
        platform: str | None = None,
        version_timeout_seconds: float = MINERU_VERSION_PROBE_TIMEOUT_SECONDS,
    ) -> None:
        self.platform = platform or os.name
        self.version_timeout_seconds = version_timeout_seconds

    async def resolve(self, preference: OcrPreference) -> MineruRuntimeStatus | None:
        if preference.provider != MINERU_PROVIDER_NAME:
            return None

        source: Literal["configured", "path"]
        if preference.mineru_executable is not None:
            executable = preference.mineru_executable
            source = "configured"
        else:
            source = "path"
            executable = shutil.which(MINERU_PROVIDER_NAME)
            if executable is None:
                return MineruRuntimeStatus(
                    available=False,
                    executable=None,
                    version=None,
                    discovery_source=source,
                    reason="MinerU executable was not found on PATH.",
                )

        try:
            completed = await _run_process(
                (executable, "--version"),
                timeout_seconds=self.version_timeout_seconds,
                termination_grace_seconds=MINERU_TERMINATION_GRACE_SECONDS,
                platform=self.platform,
            )
        except MineruRuntimeTimeoutError:
            return MineruRuntimeStatus(
                available=False,
                executable=executable,
                version=None,
                discovery_source=source,
                reason="MinerU version probe timed out.",
            )
        except (OSError, ValueError):
            return MineruRuntimeStatus(
                available=False,
                executable=executable,
                version=None,
                discovery_source=source,
                reason="MinerU executable could not be started.",
            )

        if completed.returncode != 0:
            return MineruRuntimeStatus(
                available=False,
                executable=executable,
                version=None,
                discovery_source=source,
                reason="MinerU version probe exited unsuccessfully.",
            )
        version_match = _VERSION_PATTERN.search(
            completed.stdout_tail or completed.stderr_tail
        )
        if version_match is None:
            return MineruRuntimeStatus(
                available=False,
                executable=executable,
                version=None,
                discovery_source=source,
                reason="MinerU version output was not recognized.",
            )
        return MineruRuntimeStatus(
            available=True,
            executable=executable,
            version=version_match.group(1),
            discovery_source=source,
            reason=None,
        )


_process_readiness_captured = False
_process_mineru_readiness: MineruRuntimeStatus | None = None


async def capture_process_mineru_readiness(
    preference: OcrPreference,
    *,
    resolver: MineruExecutableResolver | None = None,
) -> MineruRuntimeStatus | None:
    """Resolve active MinerU at most once for this process lifetime."""

    global _process_mineru_readiness, _process_readiness_captured
    if _process_readiness_captured:
        return _process_mineru_readiness
    readiness = await (resolver or MineruExecutableResolver()).resolve(preference)
    _process_mineru_readiness = readiness
    _process_readiness_captured = True
    return readiness


def get_process_mineru_readiness() -> MineruRuntimeStatus | None:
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

    def __init__(
        self,
        readiness: MineruRuntimeStatus,
        *,
        settings: Settings | None = None,
        invocation: MineruInvocationSettings = MineruInvocationSettings(),
        platform: str | None = None,
    ) -> None:
        if not readiness.available or readiness.executable is None:
            raise ValueError("MinerU raw execution requires an available runtime.")
        if readiness.version is None:
            raise ValueError("Available MinerU runtime must include a version.")
        app_settings = settings or get_settings()
        if (
            app_settings.ocr_task_time_limit_seconds
            <= app_settings.ocr_task_soft_time_limit_seconds
        ):
            raise ValueError("OCR hard time limit must exceed its soft time limit.")
        self.readiness = readiness
        self._version = readiness.version
        self.invocation = invocation
        self.platform = platform or os.name
        self.timeout_seconds = float(app_settings.ocr_task_soft_time_limit_seconds)
        hard_limit_margin = (
            app_settings.ocr_task_time_limit_seconds
            - app_settings.ocr_task_soft_time_limit_seconds
        )
        self.termination_grace_seconds = min(
            MINERU_TERMINATION_GRACE_SECONDS,
            max(0.1, hard_limit_margin / 2),
        )

    @asynccontextmanager
    async def run_pdf(
        self, source_pdf: bytes
    ) -> AsyncIterator[MineruRawOutputDescriptor]:
        with TemporaryDirectory(prefix="math-reader-mineru-") as temporary_dir:
            job_root = Path(temporary_dir)
            input_path = job_root / "source.pdf"
            output_root = job_root / "output"
            input_path.write_bytes(source_pdf)
            output_root.mkdir()
            argv = self._command(input_path=input_path, output_root=output_root)
            fields = {
                **self.invocation.observability_fields(),
                "ocr_provider_version": self._version,
            }
            started_at = perf_counter()
            logger.info("MinerU execution started.", extra=fields)
            failed_exit_status: int | None = None
            failed_diagnostic_tail: str | None = None
            start_failure_logged = False
            try:
                try:
                    completed = await _run_process(
                        argv,
                        timeout_seconds=self.timeout_seconds,
                        termination_grace_seconds=self.termination_grace_seconds,
                        platform=self.platform,
                    )
                except (OSError, ValueError) as exc:
                    start_failure_logged = True
                    logger.warning(
                        "MinerU executable could not be started. Backend detail: %s",
                        _safe_backend_detail(exc),
                        extra=fields,
                    )
                    raise MineruRuntimeError(
                        "MinerU executable could not be started."
                    ) from exc
                if completed.returncode != 0:
                    failed_exit_status = completed.returncode
                    failed_diagnostic_tail = (
                        completed.diagnostic_tail or "no diagnostic output"
                    )
                    raise MineruRuntimeError(
                        f"MinerU exited with status {completed.returncode}."
                    )
                descriptor = _discover_raw_output(
                    output_root,
                    job_root=job_root,
                    version=self._version,
                    invocation=self.invocation,
                )
                logger.info(
                    "MinerU execution completed.",
                    extra={
                        **descriptor.metadata.observability_fields(),
                        "duration_ms": max(
                            0,
                            round((perf_counter() - started_at) * 1000),
                        ),
                    },
                )
                try:
                    yield descriptor
                finally:
                    descriptor.close()
            except asyncio.CancelledError:
                logger.info("MinerU execution cancelled.", extra=fields)
                raise
            except Exception:
                if not start_failure_logged:
                    if failed_exit_status is None:
                        logger.warning(
                            "MinerU execution failed.", extra=fields, exc_info=True
                        )
                    else:
                        logger.warning(
                            "MinerU execution failed with status %d. Diagnostic tail: %s",
                            failed_exit_status,
                            failed_diagnostic_tail,
                            extra=fields,
                            exc_info=True,
                        )
                raise

    def _command(self, *, input_path: Path, output_root: Path) -> tuple[str, ...]:
        executable = self.readiness.executable
        assert executable is not None
        return (
            executable,
            "-p",
            str(input_path),
            "-o",
            str(output_root),
            "-m",
            self.invocation.method,
            "-b",
            self.invocation.backend,
            "--effort",
            self.invocation.effort,
        )


def _discover_raw_output(
    output_root: Path,
    *,
    job_root: Path,
    version: str,
    invocation: MineruInvocationSettings,
) -> MineruRawOutputDescriptor:
    if not _is_owned_output_root(output_root, job_root):
        raise MineruRuntimeError(
            "MinerU output directory was not a safe owned directory."
        )

    candidates: list[tuple[Path, Path, Literal["v1", "v2"]]] = []
    for markdown_path in output_root.rglob("source.md"):
        if not _is_owned_regular_file(markdown_path, output_root):
            continue
        parent = markdown_path.parent
        v2_path = parent / "source_content_list_v2.json"
        v1_path = parent / "source_content_list.json"
        if os.path.lexists(v2_path):
            if not _is_owned_regular_file(v2_path, output_root):
                raise MineruRuntimeError(
                    "MinerU v2 content-list output was not a safe regular file."
                )
            candidates.append((markdown_path, v2_path, "v2"))
        elif os.path.lexists(v1_path):
            if not _is_owned_regular_file(v1_path, output_root):
                raise MineruRuntimeError(
                    "MinerU v1 content-list output was not a safe regular file."
                )
            candidates.append((markdown_path, v1_path, "v1"))

    if not candidates:
        raise MineruRuntimeError(
            "MinerU output did not contain co-located Markdown and content-list files."
        )
    if len(candidates) != 1:
        raise MineruRuntimeError("MinerU output contained multiple matching documents.")

    markdown_path, content_list_path, content_list_version = candidates[0]
    try:
        markdown = markdown_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise MineruRuntimeError("MinerU Markdown output could not be read.") from exc
    if not markdown.strip():
        raise MineruRuntimeError("MinerU Markdown output was empty.")

    try:
        content_list = json.loads(content_list_path.read_bytes())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise MineruRuntimeError("MinerU content-list output was malformed.") from exc
    if not isinstance(content_list, list) or not content_list:
        raise MineruRuntimeError("MinerU content-list output must be a nonempty list.")
    if content_list_version == "v2":
        if not all(isinstance(page, list) for page in content_list):
            raise MineruRuntimeError(
                "MinerU v2 content-list output must contain page lists."
            )
        if not all(isinstance(entry, dict) for page in content_list for entry in page):
            raise MineruRuntimeError(
                "MinerU v2 content-list page entries must be objects."
            )

    return MineruRawOutputDescriptor(
        markdown_path=markdown_path,
        content_list_path=content_list_path,
        metadata=MineruRawOutputMetadata(
            provider=MINERU_PROVIDER_NAME,
            version=version,
            method=invocation.method,
            backend=invocation.backend,
            effort=invocation.effort,
            content_list_version=content_list_version,
        ),
    )


def _is_owned_output_root(output_root: Path, job_root: Path) -> bool:
    if output_root.is_symlink() or not output_root.is_dir():
        return False
    try:
        relative_output_root = output_root.resolve(strict=True).relative_to(
            job_root.resolve(strict=True)
        )
    except (OSError, ValueError):
        return False
    return relative_output_root != Path(".")


def _is_owned_regular_file(path: Path, output_root: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    try:
        path.resolve().relative_to(output_root.resolve())
    except (OSError, ValueError):
        return False
    return True
