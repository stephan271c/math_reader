"""Typed TeX execution backend for the optional host-tool bridge."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
import os
from pathlib import Path, PurePosixPath
import stat
from tempfile import TemporaryDirectory
from threading import Event
from typing import Literal

from app.core.config import Settings
from doc_processing.tex_source.aux_compiler import AuxProcessOutcome
from doc_processing.tex_source.compiler_execution import (
    TexEngine,
    TexExecutionBackend,
    TexExecutionQuery,
    TexSynctexExecutionOutcome,
)

from .client import AvailableHostToolSnapshot, HostToolClientError
from .contracts import TexJobRequest, TexQuery
from .runtime import (
    HostToolProcessState,
    UnavailableHostToolRuntime,
    build_host_tool_sync_client,
)
from .spool import (
    MAX_TEX_SOURCE_MEMBER_BYTES,
    HostToolSpool,
    HostToolSpoolError,
    TexSpoolResult,
)


logger = logging.getLogger(__name__)


def _source_members(source_workspace: Path) -> Mapping[str, bytes]:
    """Read one already-bounded private compiler tree without following links."""

    members: dict[str, bytes] = {}
    for raw_directory, directory_names, file_names in os.walk(
        source_workspace,
        topdown=True,
        followlinks=False,
    ):
        directory_names.sort()
        file_names.sort()
        directory = Path(raw_directory)
        for name in (*directory_names, *file_names):
            candidate = directory / name
            info = candidate.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise HostToolSpoolError("TeX compiler tree contains a symbolic link")
        for name in file_names:
            candidate = directory / name
            info = candidate.stat(follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                raise HostToolSpoolError("TeX compiler tree contains a non-file")
            if info.st_size > MAX_TEX_SOURCE_MEMBER_BYTES:
                raise HostToolSpoolError(
                    "TeX compiler tree member exceeds its byte limit"
                )
            relative = candidate.relative_to(source_workspace).as_posix()
            members[relative] = candidate.read_bytes()
    return members


def _process_outcome(status: str) -> AuxProcessOutcome:
    return AuxProcessOutcome(
        return_code=0 if status == "succeeded" else None,
        timed_out=status == "timed_out",
        runtime_unavailable=status == "unavailable",
        cancelled=status == "cancelled",
        diagnostic="",
    )


def _normalized_fls(
    payload: bytes,
    *,
    execution_source_root: str,
    source_workspace: Path,
) -> bytes:
    """Map the admitted ephemeral host prefix to this private local workspace."""

    host_prefix = execution_source_root.encode("utf-8")
    local_prefix = str(source_workspace.resolve()).encode("utf-8")
    return payload.replace(host_prefix, local_prefix)


def _publish_artifacts(
    result: TexSpoolResult,
    *,
    source_workspace: Path,
) -> None:
    workspace_root = source_workspace.resolve()
    target = PurePosixPath(result.target_member)
    exact_generated_members = {
        "fls": {target.with_suffix(".fls").as_posix()},
        "pdf": {target.with_suffix(".pdf").as_posix()},
        "synctex": {
            target.with_suffix(".synctex").as_posix(),
            target.with_suffix(".synctex.gz").as_posix(),
        },
    }
    admitted: list[tuple[Path, bytes]] = []
    seen_members: set[str] = set()
    for artifact in result.artifacts:
        if artifact.source_member in seen_members:
            raise HostToolSpoolError("TeX result repeats one artifact member")
        seen_members.add(artifact.source_member)
        relative = PurePosixPath(artifact.source_member)
        if artifact.kind == "aux" and relative.suffix != ".aux":
            raise HostToolSpoolError("TeX AUX result has an invalid member")
        if (
            artifact.kind in exact_generated_members
            and artifact.source_member not in exact_generated_members[artifact.kind]
        ):
            raise HostToolSpoolError("TeX result artifact kind is inconsistent")
        destination = source_workspace.joinpath(*relative.parts)
        resolved_parent = destination.parent.resolve()
        if not resolved_parent.is_relative_to(workspace_root):
            raise HostToolSpoolError("TeX result artifact escaped the workspace")
        if not resolved_parent.is_dir():
            raise HostToolSpoolError("TeX result artifact parent is unavailable")
        if destination.exists() or destination.is_symlink():
            info = destination.lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
                raise HostToolSpoolError(
                    "TeX result artifact replaced an unsafe member"
                )
        payload = artifact.payload
        if artifact.kind == "fls":
            payload = _normalized_fls(
                payload,
                execution_source_root=result.execution_source_root,
                source_workspace=source_workspace,
            )
        admitted.append((destination, payload))

    # Nothing touches the retained compiler workspace until the complete result
    # set has passed structural admission and every payload has been staged on the
    # same filesystem. Per-file replacements are atomic; backups let an unexpected
    # commit-time I/O failure restore the pre-publication workspace.
    with TemporaryDirectory(
        prefix="math_reader_tex_result_",
        dir=source_workspace.parent,
        ignore_cleanup_errors=True,
    ) as raw_staging_root:
        staging_root = Path(raw_staging_root)
        staged: list[Path] = []
        for index, (_, payload) in enumerate(admitted):
            staged_path = staging_root / f"staged-{index}"
            staged_path.write_bytes(payload)
            staged.append(staged_path)
        transactions: list[tuple[Path, Path, bool]] = []
        try:
            for index, ((destination, _), staged_path) in enumerate(
                zip(admitted, staged, strict=True)
            ):
                backup = staging_root / f"backup-{index}"
                had_original = destination.exists()
                if had_original:
                    os.replace(destination, backup)
                transactions.append((destination, backup, had_original))
                os.replace(staged_path, destination)
        except OSError:
            for destination, backup, had_original in reversed(transactions):
                try:
                    destination.unlink(missing_ok=True)
                    if had_original and backup.exists():
                        os.replace(backup, destination)
                except OSError:
                    logger.error("TeX result publication rollback failed.")
            raise


class UnavailableHostTexExecutionBackend:
    """Preserve static extraction without attempting an unavailable bridge."""

    def run_aux(self, **_: object) -> AuxProcessOutcome:
        return AuxProcessOutcome(
            return_code=None,
            timed_out=False,
            runtime_unavailable=True,
        )

    def run_synctex(self, **_: object) -> TexSynctexExecutionOutcome:
        return TexSynctexExecutionOutcome(
            process=AuxProcessOutcome(
                return_code=None,
                timed_out=False,
                runtime_unavailable=True,
            ),
            query_output={},
        )


class HostTexExecutionBackend:
    """Publish source state and admit only raw artifacts from typed TeX jobs."""

    def __init__(
        self,
        *,
        settings: Settings,
        capabilities: AvailableHostToolSnapshot,
    ) -> None:
        self._settings = settings
        self._capabilities = capabilities.capabilities.tex
        self._spool = HostToolSpool(settings.host_tool_spool_root)

    def _engine_available(self, engine: TexEngine) -> bool:
        return bool(getattr(self._capabilities, engine).available)

    def _run(
        self,
        *,
        phase: Literal["aux", "synctex"],
        source_workspace: Path,
        target_member: str,
        engine: TexEngine,
        queries: Sequence[TexExecutionQuery],
        timeout_seconds: float,
        cancellation_event: Event | None,
    ) -> tuple[AuxProcessOutcome, TexSpoolResult | None]:
        if not self._engine_available(engine) or (
            phase == "synctex" and not self._capabilities.synctex.available
        ):
            return _process_outcome("unavailable"), None
        try:
            job = self._spool.publish_tex_input(_source_members(source_workspace))
        except (OSError, HostToolSpoolError):
            return _process_outcome("rejected"), None
        try:
            request = TexJobRequest(
                job_id=job.job_id,
                phase=phase,
                engine=engine,
                target_member=target_member,
                timeout_seconds=timeout_seconds,
                queries=tuple(
                    TexQuery(
                        object_id=query.query_id,
                        source_member=query.source_member,
                        line=query.line,
                    )
                    for query in queries
                ),
            )
            try:
                with build_host_tool_sync_client(self._settings) as client:
                    response = client.run_tex(
                        request,
                        cancellation_event=cancellation_event,
                    )
            except (HostToolClientError, RuntimeError, ValueError):
                return _process_outcome("unavailable"), None
            process = _process_outcome(response.status)
            if response.status != "succeeded":
                return process, None
            expected_query_ids = tuple(query.query_id for query in queries)
            result = self._spool.read_tex_result(
                job.job_id,
                phase=phase,
                target_member=target_member,
                expected_query_ids=expected_query_ids,
            )
            execution_parts = PurePosixPath(result.execution_source_root).parts
            work_prefix = f".work-{job.job_id}-"
            work_directory = execution_parts[-2] if len(execution_parts) >= 2 else ""
            work_suffix = (
                work_directory[len(work_prefix) :]
                if work_directory.startswith(work_prefix)
                else ""
            )
            if (
                execution_parts[-1:] != ("source",)
                or not work_suffix
                or any(
                    not (
                        character.isascii()
                        and (character.isalnum() or character in "_-")
                    )
                    for character in work_suffix
                )
            ):
                raise HostToolSpoolError(
                    "TeX execution root does not match the requested job"
                )
            allowed_kinds = (
                {"aux", "fls"} if phase == "aux" else {"aux", "fls", "pdf", "synctex"}
            )
            if any(artifact.kind not in allowed_kinds for artifact in result.artifacts):
                raise HostToolSpoolError(
                    "TeX result contains an artifact outside its phase"
                )
            _publish_artifacts(result, source_workspace=source_workspace)
            return process, result
        except (OSError, UnicodeError, ValueError, HostToolSpoolError):
            return _process_outcome("rejected"), None
        finally:
            try:
                self._spool.cleanup_job(job.job_id)
            except (HostToolSpoolError, OSError):
                logger.warning("TeX host-tool spool cleanup failed.")

    def run_aux(
        self,
        *,
        source_workspace: Path,
        target_member: str,
        engine: TexEngine,
        timeout_seconds: float,
        cancellation_event: Event | None,
    ) -> AuxProcessOutcome:
        process, _ = self._run(
            phase="aux",
            source_workspace=source_workspace,
            target_member=target_member,
            engine=engine,
            queries=(),
            timeout_seconds=timeout_seconds,
            cancellation_event=cancellation_event,
        )
        return process

    def run_synctex(
        self,
        *,
        source_workspace: Path,
        target_member: str,
        engine: TexEngine,
        queries: Sequence[TexExecutionQuery],
        timeout_seconds: float,
        cancellation_event: Event | None,
    ) -> TexSynctexExecutionOutcome:
        process, result = self._run(
            phase="synctex",
            source_workspace=source_workspace,
            target_member=target_member,
            engine=engine,
            queries=queries,
            timeout_seconds=timeout_seconds,
            cancellation_event=cancellation_event,
        )
        output = (
            {}
            if result is None
            else {
                query_id: payload.decode("utf-8", errors="replace")
                for query_id, payload in result.query_outputs.items()
            }
        )
        return TexSynctexExecutionOutcome(process=process, query_output=output)


def build_boot_tex_execution_backend(
    settings: Settings,
    *,
    process_state: HostToolProcessState,
) -> TexExecutionBackend | None:
    """Compose direct development execution or one captured agent capability."""

    if settings.host_tool_execution_mode == "direct":
        return None
    runtime = process_state.runtime()
    if isinstance(runtime, AvailableHostToolSnapshot):
        return HostTexExecutionBackend(settings=settings, capabilities=runtime)
    if isinstance(runtime, UnavailableHostToolRuntime):
        return UnavailableHostTexExecutionBackend()
    raise RuntimeError("Agent mode captured a direct host-tool runtime.")


__all__ = [
    "HostTexExecutionBackend",
    "UnavailableHostTexExecutionBackend",
    "build_boot_tex_execution_backend",
]
