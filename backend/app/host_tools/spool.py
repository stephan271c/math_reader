"""Private shared-spool publication and admission primitives."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
import json
import os
from pathlib import Path, PurePosixPath
import secrets
import shutil
import stat
import time
from typing import Literal
from host_tool_wire import (
    FIXED_MANIFEST as _FIXED_MANIFEST,
    FIXED_MINERU_CONTENT_LIST as _FIXED_MINERU_CONTENT_LIST,
    FIXED_MINERU_INPUT as _FIXED_MINERU_INPUT,
    FIXED_MINERU_MARKDOWN as _FIXED_MINERU_MARKDOWN,
    FIXED_OPERATION as _FIXED_OPERATION,
    FIXED_RESULT_ROOT as _FIXED_RESULT_ROOT,
    FIXED_SYNCTEX_QUERIES as _FIXED_SYNCTEX_QUERIES,
    FIXED_TEX_ARTIFACT_ROOT as _FIXED_TEX_ARTIFACT_ROOT,
    FIXED_TEX_INPUT_ROOT as _FIXED_TEX_INPUT_ROOT,
    JOB_ID_LENGTH as _JOB_ID_LENGTH,
    MAX_MINERU_CONTENT_LIST_BYTES,
    MAX_MINERU_MARKDOWN_BYTES,
    MAX_MINERU_PDF_BYTES,
    MAX_MINERU_MANIFEST_BYTES,
    MAX_OPERATION_BYTES,
    MAX_RESULT_BYTES as MAX_RESULT_TOTAL_BYTES,
    MAX_RESULT_MEMBERS,
    MAX_SYNCTEX_QUERY_OUTPUT_BYTES,
    MAX_TEX_AUX_BYTES,
    MAX_TEX_FLS_BYTES,
    MAX_TEX_MEMBER_BYTES as MAX_TEX_SOURCE_MEMBER_BYTES,
    MAX_TEX_MEMBERS as MAX_TEX_SOURCE_MEMBERS,
    MAX_TEX_PDF_BYTES,
    MAX_TEX_SYNCTEX_BYTES,
    MAX_TEX_TOTAL_BYTES as MAX_TEX_SOURCE_TOTAL_BYTES,
    MAX_TEX_MANIFEST_BYTES,
    STALE_JOB_SECONDS as DEFAULT_STALE_AFTER_SECONDS,  # noqa: F401
    is_job_id,
)

from .contracts import (
    TexResultManifest,
    validate_execution_source_root,
    validate_source_member,
)


class HostToolSpoolError(RuntimeError):
    """The private spool violated its fixed publication contract."""


@dataclass(frozen=True, slots=True)
class PublishedHostToolJob:
    job_id: str
    operation: Literal["mineru", "tex", "tex_query"]


@dataclass(frozen=True, slots=True)
class MineruSpoolResult:
    markdown: bytes
    content_list: object


@dataclass(frozen=True, slots=True)
class TexSpoolArtifact:
    kind: Literal["aux", "fls", "pdf", "synctex"]
    source_member: str
    payload: bytes


@dataclass(frozen=True, slots=True)
class TexSpoolResult:
    phase: Literal["aux", "synctex_compile", "synctex_query"]
    target_member: str
    execution_source_root: str
    artifacts: tuple[TexSpoolArtifact, ...]
    query_outputs: Mapping[str, bytes]
    artifact_id: str | None = None
    return_code: int = 0
    query_return_codes: Mapping[str, int] = field(default_factory=dict)


def is_opaque_job_id(value: str) -> bool:
    return is_job_id(value)


def _staging_job_id(name: str) -> str | None:
    for prefix in (".incoming-", ".result-", ".work-"):
        if not name.startswith(prefix):
            continue
        candidate = name[len(prefix) : len(prefix) + _JOB_ID_LENGTH]
        remainder = name[len(prefix) + _JOB_ID_LENGTH :]
        if is_opaque_job_id(candidate) and (not remainder or remainder.startswith("-")):
            return candidate
    return None


def _require_private_directory(path: Path) -> None:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise HostToolSpoolError("spool root must be a real directory")
    if info.st_mode & 0o077:
        raise HostToolSpoolError("spool root permissions must exclude group and other")


def _directory_flags() -> int:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    return flags


def _open_directory(name: str | Path, *, dir_fd: int | None = None) -> int:
    descriptor = os.open(name, _directory_flags(), dir_fd=dir_fd)
    info = os.fstat(descriptor)
    if not stat.S_ISDIR(info.st_mode):
        os.close(descriptor)
        raise HostToolSpoolError("spool path is not a directory")
    return descriptor


def _relative_parts(member: str | PurePosixPath) -> tuple[str, ...]:
    raw = member.as_posix() if isinstance(member, PurePosixPath) else member
    if not raw or "\\" in raw or "\x00" in raw:
        raise HostToolSpoolError("spool member is not a POSIX relative path")
    path = PurePosixPath(raw)
    if path.is_absolute() or path.as_posix() != raw:
        raise HostToolSpoolError("spool member is not normalized")
    if any(part in {"", ".", ".."} for part in path.parts):
        raise HostToolSpoolError("spool member contains traversal")
    return path.parts


def _atomic_write(path: Path, payload: bytes, *, max_bytes: int) -> None:
    if len(payload) > max_bytes:
        raise HostToolSpoolError("spool member exceeds its byte limit")
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(temporary, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    os.replace(temporary, path)


class HostToolSpool:
    """Own atomic worker publication and strict result admission."""

    def __init__(self, root: Path) -> None:
        if not root.is_absolute():
            raise ValueError("host-tool spool root must be absolute")
        self.root = root

    def ensure_root(self) -> None:
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = _open_directory(self.root)
        try:
            os.fchmod(descriptor, 0o700)
            info = os.fstat(descriptor)
            if info.st_mode & 0o077:
                raise HostToolSpoolError(
                    "spool root permissions must exclude group and other"
                )
        finally:
            os.close(descriptor)

    def _new_job_id(self) -> str:
        for _ in range(16):
            job_id = secrets.token_hex(_JOB_ID_LENGTH // 2)
            if not (self.root / job_id).exists():
                return job_id
        raise HostToolSpoolError("could not allocate an opaque host-tool job ID")

    def _publish(
        self,
        *,
        operation: Literal["mineru", "tex", "tex_query"],
        members: Mapping[str, bytes],
    ) -> PublishedHostToolJob:
        self.ensure_root()
        job_id = self._new_job_id()
        staging = self.root / f".incoming-{job_id}-{secrets.token_hex(8)}"
        job_root = self.root / job_id
        staging.mkdir(mode=0o700)
        try:
            for member, payload in members.items():
                parts = _relative_parts(member)
                destination = staging.joinpath(*parts)
                destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                _atomic_write(
                    destination,
                    payload,
                    max_bytes=max(
                        MAX_MINERU_PDF_BYTES,
                        MAX_TEX_SOURCE_MEMBER_BYTES,
                    ),
                )
            _atomic_write(
                staging / _FIXED_OPERATION,
                json.dumps(
                    {"operation": operation},
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode("ascii"),
                max_bytes=MAX_OPERATION_BYTES,
            )
            os.replace(staging, job_root)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return PublishedHostToolJob(job_id=job_id, operation=operation)

    def publish_mineru_input(self, source_pdf: bytes) -> PublishedHostToolJob:
        if len(source_pdf) > MAX_MINERU_PDF_BYTES:
            raise HostToolSpoolError("MinerU PDF exceeds the spool input limit")
        return self._publish(
            operation="mineru",
            members={_FIXED_MINERU_INPUT.as_posix(): source_pdf},
        )

    def publish_tex_input(
        self,
        source_members: Mapping[str, bytes],
    ) -> PublishedHostToolJob:
        if not source_members or len(source_members) > MAX_TEX_SOURCE_MEMBERS:
            raise HostToolSpoolError("TeX source member count is outside limits")
        admitted: dict[str, bytes] = {}
        total_bytes = 0
        for member, payload in source_members.items():
            try:
                normalized = validate_source_member(member)
            except ValueError as exc:
                raise HostToolSpoolError("TeX source member is unsafe") from exc
            if len(payload) > MAX_TEX_SOURCE_MEMBER_BYTES:
                raise HostToolSpoolError("TeX source member exceeds its byte limit")
            total_bytes += len(payload)
            if total_bytes > MAX_TEX_SOURCE_TOTAL_BYTES:
                raise HostToolSpoolError("TeX source tree exceeds its byte limit")
            admitted[f"{_FIXED_TEX_INPUT_ROOT.as_posix()}/{normalized}"] = payload
        return self._publish(operation="tex", members=admitted)

    def publish_tex_query(self) -> PublishedHostToolJob:
        """Publish one empty control job for artifact-bound SyncTeX output."""

        return self._publish(operation="tex_query", members={})

    def resolve_member(
        self,
        job_id: str,
        member: str | PurePosixPath,
        *,
        require_file: bool = True,
    ) -> Path:
        if not is_opaque_job_id(job_id):
            raise HostToolSpoolError("invalid host-tool job ID")
        parts = _relative_parts(member)
        job_root = self.root / job_id
        if job_root.is_symlink() or not job_root.is_dir():
            raise HostToolSpoolError("host-tool job does not exist")
        current = job_root
        for index, part in enumerate(parts):
            current = current / part
            try:
                info = current.lstat()
            except FileNotFoundError as exc:
                raise HostToolSpoolError("expected spool member is missing") from exc
            if stat.S_ISLNK(info.st_mode):
                raise HostToolSpoolError("spool member may not be a symbolic link")
            if index < len(parts) - 1 and not stat.S_ISDIR(info.st_mode):
                raise HostToolSpoolError("spool member parent is not a directory")
        if require_file and not current.is_file():
            raise HostToolSpoolError("spool member is not a regular file")
        if not require_file and not current.is_dir():
            raise HostToolSpoolError("spool member is not a directory")
        return current

    def _read_member(
        self,
        job_id: str,
        member: str | PurePosixPath,
        *,
        max_bytes: int,
    ) -> bytes:
        if not is_opaque_job_id(job_id):
            raise HostToolSpoolError("invalid host-tool job ID")
        parts = _relative_parts(member)
        descriptors: list[int] = []
        try:
            root_fd = _open_directory(self.root)
            descriptors.append(root_fd)
            job_fd = _open_directory(job_id, dir_fd=root_fd)
            descriptors.append(job_fd)
            parent_fd = job_fd
            for part in parts[:-1]:
                parent_fd = _open_directory(part, dir_fd=parent_fd)
                descriptors.append(parent_fd)
            flags = os.O_RDONLY
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            file_fd = os.open(parts[-1], flags, dir_fd=parent_fd)
            descriptors.append(file_fd)
            info = os.fstat(file_fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise HostToolSpoolError(
                    "spool member is not one unlinked regular file"
                )
            if info.st_size > max_bytes:
                raise HostToolSpoolError("spool member exceeds its byte limit")
            chunks: list[bytes] = []
            remaining = max_bytes + 1
            while remaining > 0:
                chunk = os.read(file_fd, min(1024 * 1024, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            payload = b"".join(chunks)
            if len(payload) > max_bytes or os.read(file_fd, 1):
                raise HostToolSpoolError("spool member grew beyond its byte limit")
            return payload
        except OSError as exc:
            raise HostToolSpoolError("spool member could not be opened safely") from exc
        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)

    def publish_result(
        self,
        job_id: str,
        *,
        operation: Literal["mineru", "tex"],
        members: Mapping[str, bytes],
    ) -> None:
        """Atomically publish a complete result set for a known input job."""

        if not is_opaque_job_id(job_id):
            raise HostToolSpoolError("invalid host-tool job ID")
        job_root = self.root / job_id
        if job_root.is_symlink() or not job_root.is_dir():
            raise HostToolSpoolError("host-tool job does not exist")
        if (job_root / _FIXED_RESULT_ROOT).exists():
            raise HostToolSpoolError("host-tool result already exists")
        normalized: dict[str, bytes] = {}
        for member, payload in members.items():
            parts = _relative_parts(member)
            normalized[PurePosixPath(*parts).as_posix()] = payload
        if operation == "mineru" and set(normalized) != {
            _FIXED_MINERU_MARKDOWN.name,
            _FIXED_MINERU_CONTENT_LIST.name,
        }:
            raise HostToolSpoolError("MinerU result has unexpected members")
        if operation == "tex" and any(
            not (
                member.startswith(f"{_FIXED_TEX_ARTIFACT_ROOT.name}/")
                or member == _FIXED_SYNCTEX_QUERIES.name
            )
            for member in normalized
        ):
            raise HostToolSpoolError("TeX result has an unexpected member")
        manifest = {
            "operation": operation,
            "status": "succeeded",
            "artifacts": [
                f"{_FIXED_RESULT_ROOT.as_posix()}/{member}"
                for member in sorted(normalized)
            ],
        }
        manifest_bytes = json.dumps(
            manifest,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        manifest_limit = (
            MAX_MINERU_MANIFEST_BYTES
            if operation == "mineru"
            else MAX_TEX_MANIFEST_BYTES
        )
        if len(manifest_bytes) > manifest_limit:
            raise HostToolSpoolError("result manifest exceeds its byte limit")
        files = {
            _FIXED_MANIFEST,
            *(_FIXED_RESULT_ROOT / member for member in normalized),
        }
        directories = {_FIXED_RESULT_ROOT}
        for member in files:
            parent = member.parent
            while parent != PurePosixPath("."):
                directories.add(parent)
                parent = parent.parent
        if len(files) + len(directories) > MAX_RESULT_MEMBERS:
            raise HostToolSpoolError("result tree exceeds its member limit")
        if (
            len(manifest_bytes) + sum(map(len, normalized.values()))
            > MAX_RESULT_TOTAL_BYTES
        ):
            raise HostToolSpoolError("result tree exceeds its byte limit")
        staging = job_root / f".result-{secrets.token_hex(8)}"
        staging.mkdir(mode=0o700)
        try:
            for member, payload in normalized.items():
                destination = staging.joinpath(*PurePosixPath(member).parts)
                destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                _atomic_write(destination, payload, max_bytes=MAX_RESULT_TOTAL_BYTES)
            _atomic_write(
                staging / _FIXED_MANIFEST.name,
                manifest_bytes,
                max_bytes=manifest_limit,
            )
            os.replace(staging, job_root / _FIXED_RESULT_ROOT)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def read_mineru_result(self, job_id: str) -> MineruSpoolResult:
        expected = {
            "operation": "mineru",
            "status": "succeeded",
            "artifacts": [
                _FIXED_MINERU_MARKDOWN.as_posix(),
                _FIXED_MINERU_CONTENT_LIST.as_posix(),
            ],
        }
        try:
            manifest_bytes = self._read_member(
                job_id,
                _FIXED_MANIFEST,
                max_bytes=MAX_MINERU_MANIFEST_BYTES,
            )
            if json.loads(manifest_bytes) != expected:
                raise HostToolSpoolError("MinerU result manifest is malformed")
            markdown = self._read_member(
                job_id,
                _FIXED_MINERU_MARKDOWN,
                max_bytes=MAX_MINERU_MARKDOWN_BYTES,
            )
            content_list_bytes = self._read_member(
                job_id,
                _FIXED_MINERU_CONTENT_LIST,
                max_bytes=MAX_MINERU_CONTENT_LIST_BYTES,
            )
            content_list = json.loads(content_list_bytes)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise HostToolSpoolError("MinerU result is malformed") from exc
        members, directories = self._inspect_result_tree(job_id)
        if set(members) != {
            _FIXED_MANIFEST,
            _FIXED_MINERU_MARKDOWN,
            _FIXED_MINERU_CONTENT_LIST,
        } or set(directories) != {_FIXED_RESULT_ROOT}:
            raise HostToolSpoolError("MinerU result contains unexpected members")
        return MineruSpoolResult(markdown=markdown, content_list=content_list)

    def read_tex_result(
        self,
        job_id: str,
        *,
        phase: Literal["aux", "synctex_compile", "synctex_query"],
        target_member: str,
        expected_query_ids: Collection[str] = (),
    ) -> TexSpoolResult:
        """Admit one exact raw TeX result without interpreting its contents."""

        try:
            manifest = TexResultManifest.model_validate_json(
                self._read_member(
                    job_id,
                    _FIXED_MANIFEST,
                    max_bytes=MAX_TEX_MANIFEST_BYTES,
                )
            )
        except Exception as exc:
            if isinstance(exc, HostToolSpoolError):
                raise
            raise HostToolSpoolError("TeX result manifest is malformed") from exc
        if manifest.phase != phase or manifest.target_member != target_member:
            raise HostToolSpoolError("TeX result does not match the requested phase")
        try:
            validate_execution_source_root(job_id, manifest.execution_source_root)
        except ValueError as exc:
            raise HostToolSpoolError(
                "TeX execution root does not match the requested job"
            ) from exc
        query_ids = tuple(reference.object_id for reference in manifest.queries)
        if set(query_ids) != set(expected_query_ids) or len(query_ids) != len(
            tuple(expected_query_ids)
        ):
            raise HostToolSpoolError("TeX result query identities do not match")
        limits = {
            "aux": MAX_TEX_AUX_BYTES,
            "fls": MAX_TEX_FLS_BYTES,
            "pdf": MAX_TEX_PDF_BYTES,
            "synctex": MAX_TEX_SYNCTEX_BYTES,
        }
        artifacts = tuple(
            TexSpoolArtifact(
                kind=reference.kind,
                source_member=reference.source_member,
                payload=self._read_member(
                    job_id,
                    reference.result_member,
                    max_bytes=limits[reference.kind],
                ),
            )
            for reference in manifest.artifacts
        )
        query_outputs = {
            reference.object_id: self._read_member(
                job_id,
                reference.result_member,
                max_bytes=MAX_SYNCTEX_QUERY_OUTPUT_BYTES,
            )
            for reference in manifest.queries
        }
        query_return_codes = {
            reference.object_id: reference.return_code for reference in manifest.queries
        }
        expected_members = {
            _FIXED_MANIFEST,
            *(
                PurePosixPath(reference.result_member)
                for reference in manifest.artifacts
            ),
            *(PurePosixPath(reference.result_member) for reference in manifest.queries),
        }
        members, directories = self._inspect_result_tree(job_id)
        expected_directories = {_FIXED_RESULT_ROOT}
        for member in expected_members:
            parent = member.parent
            while parent != PurePosixPath("."):
                expected_directories.add(parent)
                parent = parent.parent
        if set(members) != expected_members or set(directories) != expected_directories:
            raise HostToolSpoolError("TeX result contains unexpected members")
        return TexSpoolResult(
            phase=phase,
            target_member=target_member,
            execution_source_root=manifest.execution_source_root,
            artifacts=artifacts,
            query_outputs=query_outputs,
            artifact_id=manifest.artifact_id,
            return_code=manifest.return_code,
            query_return_codes=query_return_codes,
        )

    def inspect_result_tree(self, job_id: str) -> tuple[PurePosixPath, ...]:
        members, _directories = self._inspect_result_tree(job_id)
        return members

    def _inspect_result_tree(
        self, job_id: str
    ) -> tuple[tuple[PurePosixPath, ...], tuple[PurePosixPath, ...]]:
        if not is_opaque_job_id(job_id):
            raise HostToolSpoolError("invalid host-tool job ID")
        members: list[PurePosixPath] = []
        directories: list[PurePosixPath] = [_FIXED_RESULT_ROOT]
        total_bytes = 0
        descriptors: list[int] = []

        def walk(directory_fd: int, prefix: PurePosixPath) -> None:
            nonlocal total_bytes
            try:
                names = sorted(os.listdir(directory_fd))
            except OSError as exc:
                raise HostToolSpoolError("result tree could not be listed") from exc
            for name in names:
                try:
                    info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                except OSError as exc:
                    raise HostToolSpoolError(
                        "result member could not be inspected"
                    ) from exc
                relative = prefix / name
                if stat.S_ISLNK(info.st_mode):
                    raise HostToolSpoolError("result tree contains a symbolic link")
                if stat.S_ISDIR(info.st_mode):
                    directories.append(relative)
                    if len(members) + len(directories) > MAX_RESULT_MEMBERS:
                        raise HostToolSpoolError("result tree exceeds its member limit")
                    child_fd = _open_directory(name, dir_fd=directory_fd)
                    descriptors.append(child_fd)
                    walk(child_fd, relative)
                    continue
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise HostToolSpoolError("result tree contains an unsafe member")
                total_bytes += info.st_size
                if total_bytes > MAX_RESULT_TOTAL_BYTES:
                    raise HostToolSpoolError("result tree exceeds its byte limit")
                members.append(relative)
                if len(members) + len(directories) > MAX_RESULT_MEMBERS:
                    raise HostToolSpoolError("result tree exceeds its member limit")

        try:
            root_fd = _open_directory(self.root)
            descriptors.append(root_fd)
            job_fd = _open_directory(job_id, dir_fd=root_fd)
            descriptors.append(job_fd)
            result_fd = _open_directory(_FIXED_RESULT_ROOT.name, dir_fd=job_fd)
            descriptors.append(result_fd)
            walk(result_fd, _FIXED_RESULT_ROOT)
        except OSError as exc:
            raise HostToolSpoolError("result tree could not be opened safely") from exc
        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)
        return tuple(members), tuple(directories)

    def cleanup_job(self, job_id: str) -> None:
        if not is_opaque_job_id(job_id):
            raise HostToolSpoolError("invalid host-tool job ID")
        job_root = self.root / job_id
        if not job_root.exists():
            return
        if job_root.is_symlink() or not job_root.is_dir():
            raise HostToolSpoolError("refusing to clean an unsafe job root")
        shutil.rmtree(job_root)

    def recover_stale_jobs(
        self,
        *,
        stale_after_seconds: float,
        now: float | None = None,
        active_job_ids: Collection[str] = (),
    ) -> tuple[str, ...]:
        if stale_after_seconds <= 0:
            raise ValueError("stale age must be positive")
        self.ensure_root()
        selected_now = time.time() if now is None else now
        removed: list[str] = []
        for child in self.root.iterdir():
            if child.is_symlink() or not child.is_dir():
                continue
            name = child.name
            staging_job_id = _staging_job_id(name)
            if name in active_job_ids or staging_job_id in active_job_ids:
                continue
            is_job = is_opaque_job_id(name)
            is_staging = staging_job_id is not None
            if not (is_job or is_staging):
                continue
            if selected_now - child.stat().st_mtime < stale_after_seconds:
                if is_job:
                    self._recover_nested_result_staging(
                        child,
                        stale_after_seconds=stale_after_seconds,
                        now=selected_now,
                    )
                continue
            shutil.rmtree(child)
            removed.append(name)
        return tuple(sorted(removed))

    @staticmethod
    def _recover_nested_result_staging(
        job_root: Path,
        *,
        stale_after_seconds: float,
        now: float,
    ) -> None:
        for child in job_root.iterdir():
            if (
                child.name.startswith(".result-")
                and not child.is_symlink()
                and child.is_dir()
                and now - child.stat().st_mtime >= stale_after_seconds
            ):
                shutil.rmtree(child)
