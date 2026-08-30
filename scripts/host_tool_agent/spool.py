"""Descriptor-confined spool admission and atomic artifact publication."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import time
from typing import Literal

from host_tool_wire import (
    FIXED_MANIFEST,
    FIXED_MINERU_INPUT,
    FIXED_OPERATION,
    FIXED_RESULT_ROOT,
    FIXED_TEX_ARTIFACT_ROOT,
    FIXED_TEX_INPUT_ROOT,
    JOB_ID_RE as _JOB_ID_RE,
    MAX_EXECUTION_SOURCE_ROOT_LENGTH,
    MAX_MINERU_MANIFEST_BYTES,
    MAX_MINERU_PDF_BYTES,
    MAX_OPERATION_BYTES,
    MAX_RESULT_BYTES,
    MAX_RESULT_MEMBERS,
    MAX_TEX_AUX_BYTES,
    MAX_TEX_FLS_BYTES,
    MAX_TEX_MEMBER_BYTES,
    MAX_TEX_MEMBERS,
    MAX_TEX_PDF_BYTES,
    MAX_TEX_SYNCTEX_BYTES,
    MAX_TEX_TOTAL_BYTES,
    MAX_TEX_MANIFEST_BYTES,
    STAGING_JOB_RE as _STAGING_JOB_RE,
    STALE_JOB_SECONDS,
    WireError,
    loads_strict as _loads_strict,
    require_exact_object as _require_exact_object,
    validate_source_member as _validate_wire_member,
)

from .types import Configuration


RequestRejected = WireError
MAX_TEX_RESULT_BYTES = MAX_RESULT_BYTES
MAX_TEX_RESULT_MEMBERS = MAX_RESULT_MEMBERS


@dataclass(slots=True)
class AdmittedJobDirectory:
    """Stable directory handles for one admitted spool job."""

    job_id: str
    root_fd: int
    job_fd: int

    def verify_binding(self) -> None:
        expected = os.fstat(self.job_fd)
        current = os.stat(self.job_id, dir_fd=self.root_fd, follow_symlinks=False)
        if not stat.S_ISDIR(current.st_mode) or (current.st_dev, current.st_ino) != (
            expected.st_dev,
            expected.st_ino,
        ):
            raise RequestRejected("job_binding_changed")

    def close(self) -> None:
        os.close(self.job_fd)
        os.close(self.root_fd)

    def __enter__(self) -> AdmittedJobDirectory:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _is_regular_file(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    return (
        stat.S_ISREG(info.st_mode)
        and not stat.S_ISLNK(info.st_mode)
        and info.st_nlink == 1
    )


def _read_regular_bounded(path: Path, *, max_bytes: int) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size > max_bytes
        ):
            raise RequestRejected("unsafe_spool_member")
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        payload = b"".join(chunks)
        if len(payload) > max_bytes or os.read(descriptor, 1):
            raise RequestRejected("result_too_large")
        return payload
    finally:
        os.close(descriptor)


def _directory_flags() -> int:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    return flags


def _open_directory(name: str | Path, *, dir_fd: int | None = None) -> int:
    descriptor = os.open(name, _directory_flags(), dir_fd=dir_fd)
    if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise RequestRejected("unsafe_spool_member")
    return descriptor


def _read_regular_at(directory_fd: int, name: str, *, max_bytes: int) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(name, flags, dir_fd=directory_fd)
    try:
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size > max_bytes
        ):
            raise RequestRejected("unsafe_spool_member")
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        payload = b"".join(chunks)
        if len(payload) > max_bytes or os.read(descriptor, 1):
            raise RequestRejected("input_too_large")
        return payload
    finally:
        os.close(descriptor)


def _read_member_at(directory_fd: int, member: str, *, max_bytes: int) -> bytes:
    parts = PurePosixPath(_validate_wire_member(member)).parts
    current_fd = os.dup(directory_fd)
    try:
        for part in parts[:-1]:
            next_fd = _open_directory(part, dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd
        return _read_regular_at(current_fd, parts[-1], max_bytes=max_bytes)
    finally:
        os.close(current_fd)


def _open_admitted_job(
    configuration: Configuration,
    job_id: str,
    operation: Literal["mineru", "tex"],
    *,
    allow_result: bool = False,
) -> tuple[Path, list[int], int]:
    descriptors: list[int] = []
    try:
        root_fd = _open_directory(configuration.spool_root)
        descriptors.append(root_fd)
        job_fd = _open_directory(job_id, dir_fd=root_fd)
        descriptors.append(job_fd)
        expected = {FIXED_OPERATION.as_posix(), FIXED_TEX_INPUT_ROOT.parts[0]}
        if allow_result:
            expected.add(FIXED_RESULT_ROOT.name)
        if set(os.listdir(job_fd)) != expected:
            raise RequestRejected("unexpected_spool_member")
        operation_value = _loads_strict(
            _read_regular_at(
                job_fd, FIXED_OPERATION.as_posix(), max_bytes=MAX_OPERATION_BYTES
            )
        )
        if operation_value != {"operation": operation}:
            raise RequestRejected("invalid_operation")
        input_fd = _open_directory("input", dir_fd=job_fd)
        descriptors.append(input_fd)
        return configuration.spool_root / job_id, descriptors, input_fd
    except BaseException:
        for descriptor in reversed(descriptors):
            os.close(descriptor)
        raise


def _write_private_file(path: Path, payload: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            stream.write(payload)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _copy_tex_tree_from_fd(
    source_fd: int,
    destination: Path,
    *,
    prefix: PurePosixPath = PurePosixPath(),
    counters: list[int],
) -> None:
    for name in sorted(os.listdir(source_fd)):
        relative = prefix / name
        member = _validate_wire_member(relative.as_posix())
        info = os.stat(name, dir_fd=source_fd, follow_symlinks=False)
        target = destination.joinpath(*PurePosixPath(member).parts)
        if stat.S_ISDIR(info.st_mode):
            counters[0] += 1
            if counters[0] > MAX_TEX_MEMBERS:
                raise RequestRejected("source_tree_too_large")
            child_fd = _open_directory(name, dir_fd=source_fd)
            try:
                target.mkdir(mode=0o700)
                _copy_tex_tree_from_fd(
                    child_fd,
                    destination,
                    prefix=relative,
                    counters=counters,
                )
            finally:
                os.close(child_fd)
            continue
        payload = _read_regular_at(
            source_fd,
            name,
            max_bytes=MAX_TEX_MEMBER_BYTES,
        )
        counters[0] += 1
        counters[1] += len(payload)
        if counters[0] > MAX_TEX_MEMBERS or counters[1] > MAX_TEX_TOTAL_BYTES:
            raise RequestRejected("source_tree_too_large")
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _write_private_file(target, payload)


def _materialize_mineru_input(
    configuration: Configuration,
    job_id: str,
    destination: Path,
) -> AdmittedJobDirectory:
    _job_root, descriptors, input_fd = _open_admitted_job(
        configuration,
        job_id,
        "mineru",
    )
    try:
        if set(os.listdir(input_fd)) != {FIXED_MINERU_INPUT.name}:
            raise RequestRejected("unexpected_spool_member")
        payload = _read_regular_at(
            input_fd,
            FIXED_MINERU_INPUT.name,
            max_bytes=MAX_MINERU_PDF_BYTES,
        )
        if not payload:
            raise RequestRejected("input_too_large")
        _write_private_file(destination, payload)
        root_fd = os.dup(descriptors[0])
        try:
            job_fd = os.dup(descriptors[1])
        except BaseException:
            os.close(root_fd)
            raise
        return AdmittedJobDirectory(job_id, root_fd, job_fd)
    except OSError as exc:
        raise RequestRejected("unsafe_spool_member") from exc
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def _materialize_tex_input(
    configuration: Configuration,
    job_id: str,
    destination: Path,
    *,
    target_member: str,
    allow_result: bool = False,
) -> AdmittedJobDirectory:
    _job_root, descriptors, input_fd = _open_admitted_job(
        configuration,
        job_id,
        "tex",
        allow_result=allow_result,
    )
    try:
        if set(os.listdir(input_fd)) != {FIXED_TEX_INPUT_ROOT.name}:
            raise RequestRejected("unexpected_spool_member")
        source_fd = _open_directory(FIXED_TEX_INPUT_ROOT.name, dir_fd=input_fd)
        descriptors.append(source_fd)
        counters = [0, 0]
        _copy_tex_tree_from_fd(source_fd, destination, counters=counters)
        if counters[0] == 0:
            raise RequestRejected("source_tree_too_large")
        target = destination.joinpath(*PurePosixPath(target_member).parts)
        if not _is_regular_file(target):
            raise RequestRejected("target_not_found")
        root_fd = os.dup(descriptors[0])
        try:
            job_fd = os.dup(descriptors[1])
        except BaseException:
            os.close(root_fd)
            raise
        return AdmittedJobDirectory(job_id, root_fd, job_fd)
    except OSError as exc:
        raise RequestRejected("unsafe_spool_member") from exc
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def _admit_query_job(configuration: Configuration, job_id: str) -> AdmittedJobDirectory:
    descriptors: list[int] = []
    try:
        root_fd = _open_directory(configuration.spool_root)
        descriptors.append(root_fd)
        job_fd = _open_directory(job_id, dir_fd=root_fd)
        descriptors.append(job_fd)
        if set(os.listdir(job_fd)) != {FIXED_OPERATION.as_posix()}:
            raise RequestRejected("unexpected_spool_member")
        operation = _loads_strict(
            _read_regular_at(
                job_fd, FIXED_OPERATION.as_posix(), max_bytes=MAX_OPERATION_BYTES
            )
        )
        if operation != {"operation": "tex_query"}:
            raise RequestRejected("invalid_operation")
        return AdmittedJobDirectory(job_id, os.dup(root_fd), os.dup(job_fd))
    except OSError as exc:
        raise RequestRejected("unsafe_spool_member") from exc
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def _atomic_write_at(
    directory_fd: int,
    name: str,
    payload: bytes,
    *,
    max_bytes: int,
) -> None:
    if len(payload) > max_bytes:
        raise RequestRejected("result_too_large")
    temporary = f".{name}.{os.urandom(8).hex()}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(temporary, flags, 0o600, dir_fd=directory_fd)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(
            temporary,
            name,
            src_dir_fd=directory_fd,
            dst_dir_fd=directory_fd,
        )
    except BaseException:
        try:
            os.unlink(temporary, dir_fd=directory_fd)
        except FileNotFoundError:
            pass
        raise


def _open_result_parent(root_fd: int, member: str) -> tuple[int, str]:
    parts = PurePosixPath(_validate_wire_member(member)).parts
    current_fd = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            try:
                os.mkdir(part, mode=0o700, dir_fd=current_fd)
                os.fsync(current_fd)
            except FileExistsError:
                pass
            next_fd = _open_directory(part, dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd
        return current_fd, parts[-1]
    except BaseException:
        os.close(current_fd)
        raise


def _remove_tree_at(parent_fd: int, name: str) -> None:
    try:
        directory_fd = _open_directory(name, dir_fd=parent_fd)
    except OSError:
        return
    try:
        for child in os.listdir(directory_fd):
            info = os.stat(child, dir_fd=directory_fd, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode):
                _remove_tree_at(directory_fd, child)
            else:
                os.unlink(child, dir_fd=directory_fd)
    finally:
        os.close(directory_fd)
    os.rmdir(name, dir_fd=parent_fd)


def _result_tree_budget(
    artifacts: dict[str, bytes], manifest: dict[str, object]
) -> tuple[dict[str, bytes], bytes]:
    """Validate the exact tree the worker will inspect before publication."""

    normalized: dict[str, bytes] = {}
    for raw_member, payload in artifacts.items():
        member = PurePosixPath(_validate_wire_member(raw_member)).as_posix()
        if member == FIXED_MANIFEST.name or member in normalized:
            raise RequestRejected("unexpected_result_member")
        normalized[member] = payload
    manifest_bytes = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode(
        "utf-8"
    )
    manifest_limit = (
        MAX_MINERU_MANIFEST_BYTES
        if manifest.get("operation") == "mineru"
        else MAX_TEX_MANIFEST_BYTES
    )
    if len(manifest_bytes) > manifest_limit:
        raise RequestRejected("result_too_large")

    files = {FIXED_MANIFEST, *(FIXED_RESULT_ROOT / item for item in normalized)}
    directories = {FIXED_RESULT_ROOT}
    for member in files:
        parent = member.parent
        while parent != PurePosixPath("."):
            directories.add(parent)
            parent = parent.parent
    if len(files) + len(directories) > MAX_RESULT_MEMBERS:
        raise RequestRejected("result_too_large")
    if len(manifest_bytes) + sum(map(len, normalized.values())) > MAX_RESULT_BYTES:
        raise RequestRejected("result_too_large")
    return normalized, manifest_bytes


def _publish_result(
    job: AdmittedJobDirectory,
    artifacts: dict[str, bytes],
    manifest: dict[str, object],
) -> None:
    job.verify_binding()
    artifacts, manifest_bytes = _result_tree_budget(artifacts, manifest)
    staging = f".result-{os.urandom(8).hex()}"
    os.mkdir(staging, mode=0o700, dir_fd=job.job_fd)
    staging_fd = _open_directory(staging, dir_fd=job.job_fd)
    try:
        for member, payload in artifacts.items():
            parent_fd, name = _open_result_parent(staging_fd, member)
            try:
                _atomic_write_at(
                    parent_fd,
                    name,
                    payload,
                    max_bytes=MAX_TEX_RESULT_BYTES,
                )
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
        _atomic_write_at(
            staging_fd,
            FIXED_MANIFEST.name,
            manifest_bytes,
            max_bytes=(
                MAX_MINERU_MANIFEST_BYTES
                if manifest.get("operation") == "mineru"
                else MAX_TEX_MANIFEST_BYTES
            ),
        )
        os.fsync(staging_fd)
        job.verify_binding()
        os.replace(
            staging,
            FIXED_RESULT_ROOT.name,
            src_dir_fd=job.job_fd,
            dst_dir_fd=job.job_fd,
        )
        os.fsync(job.job_fd)
        try:
            job.verify_binding()
        except BaseException:
            _remove_tree_at(job.job_fd, FIXED_RESULT_ROOT.name)
            os.fsync(job.job_fd)
            raise
    except BaseException:
        try:
            _remove_tree_at(job.job_fd, staging)
        except OSError:
            pass
        raise
    finally:
        os.close(staging_fd)


def _collect_aux_artifacts(
    workspace: Path,
) -> tuple[dict[str, bytes], list[dict[str, str]]]:
    artifacts: dict[str, bytes] = {}
    descriptions: list[dict[str, str]] = []
    total = 0
    for path in sorted(workspace.rglob("*")):
        if path.is_symlink():
            raise RequestRejected("unsafe_tex_result")
        if not path.is_file() or path.suffix.lower() not in {".aux", ".fls"}:
            continue
        relative = path.relative_to(workspace).as_posix()
        member = f"{FIXED_TEX_ARTIFACT_ROOT.name}/{relative}"
        kind = path.suffix.lower().removeprefix(".")
        payload = _read_regular_bounded(
            path,
            max_bytes={"aux": MAX_TEX_AUX_BYTES, "fls": MAX_TEX_FLS_BYTES}[kind],
        )
        total += len(payload)
        if len(artifacts) >= MAX_TEX_RESULT_MEMBERS or total > MAX_TEX_RESULT_BYTES:
            raise RequestRejected("tex_result_too_large")
        artifacts[member] = payload
        descriptions.append(
            {
                "kind": kind,
                "source_member": relative,
                "result_member": f"{FIXED_RESULT_ROOT.as_posix()}/{member}",
            }
        )
    return artifacts, descriptions


def _load_compile_manifest(
    artifact_job: AdmittedJobDirectory,
    *,
    artifact_job_id: str,
    artifact_id: str,
    target_member: str,
) -> dict[str, object]:
    manifest_bytes = _read_member_at(
        artifact_job.job_fd,
        FIXED_MANIFEST.as_posix(),
        max_bytes=MAX_TEX_MANIFEST_BYTES,
    )
    value = _loads_strict(manifest_bytes)
    manifest = _require_exact_object(
        value,
        required={
            "operation",
            "status",
            "phase",
            "target_member",
            "execution_source_root",
            "artifact_id",
            "return_code",
            "artifacts",
            "queries",
        },
    )
    if (
        manifest["operation"] != "tex"
        or manifest["status"] != "succeeded"
        or manifest["phase"] != "synctex_compile"
        or manifest["target_member"] != target_member
        or manifest["artifact_id"] != artifact_id
        or type(manifest["return_code"]) is not int
        or manifest["queries"] != []
    ):
        raise RequestRejected("artifact_mismatch")
    execution_root = manifest["execution_source_root"]
    if (
        not isinstance(execution_root, str)
        or not 1 <= len(execution_root) <= MAX_EXECUTION_SOURCE_ROOT_LENGTH
    ):
        raise RequestRejected("artifact_mismatch")
    expected_fragment = f"/.work-{artifact_job_id}-"
    if expected_fragment not in execution_root or not execution_root.endswith(
        "/source"
    ):
        raise RequestRejected("artifact_mismatch")
    if not isinstance(manifest["artifacts"], list):
        raise RequestRejected("artifact_mismatch")
    expected_members = {FIXED_MANIFEST.as_posix()}
    seen_sources: set[tuple[object, object]] = set()
    retained_bytes = len(manifest_bytes)
    kind_limits = {
        "aux": MAX_TEX_AUX_BYTES,
        "fls": MAX_TEX_FLS_BYTES,
        "pdf": MAX_TEX_PDF_BYTES,
        "synctex": MAX_TEX_SYNCTEX_BYTES,
    }
    for raw_reference in manifest["artifacts"]:
        reference = _require_exact_object(
            raw_reference, required={"kind", "source_member", "result_member"}
        )
        kind = reference["kind"]
        if not isinstance(kind, str) or kind not in kind_limits:
            raise RequestRejected("artifact_mismatch")
        source_member = _validate_wire_member(reference["source_member"])
        result_member = _validate_wire_member(reference["result_member"])
        if result_member != f"{FIXED_TEX_ARTIFACT_ROOT.as_posix()}/{source_member}":
            raise RequestRejected("artifact_mismatch")
        valid_suffix = {
            "aux": source_member.endswith(".aux"),
            "fls": source_member.endswith(".fls"),
            "pdf": source_member.endswith(".pdf"),
            "synctex": source_member.endswith((".synctex", ".synctex.gz")),
        }[kind]
        if not valid_suffix:
            raise RequestRejected("artifact_mismatch")
        source_key = (kind, source_member)
        if source_key in seen_sources or result_member in expected_members:
            raise RequestRejected("artifact_mismatch")
        seen_sources.add(source_key)
        expected_members.add(result_member)
        try:
            payload = _read_member_at(
                artifact_job.job_fd,
                result_member,
                max_bytes=kind_limits[kind],
            )
        except OSError as exc:
            raise RequestRejected("artifact_mismatch") from exc
        retained_bytes += len(payload)
        if retained_bytes > MAX_RESULT_BYTES:
            raise RequestRejected("artifact_mismatch")
    retained_members, directories = retained_result_inventory(artifact_job.job_fd)
    expected_directories = {FIXED_RESULT_ROOT}
    for member in map(PurePosixPath, expected_members):
        parent = member.parent
        while parent != PurePosixPath("."):
            expected_directories.add(parent)
            parent = parent.parent
    if (
        retained_members != expected_members
        or directories != expected_directories
        or len(retained_members) + len(directories) > MAX_RESULT_MEMBERS
    ):
        raise RequestRejected("artifact_mismatch")
    return manifest


def _copy_retained_synctex_artifacts(
    artifact_job: AdmittedJobDirectory,
    manifest: dict[str, object],
    *,
    artifact_job_id: str,
    source_workspace: Path,
    target_member: str,
) -> tuple[Path, Path]:
    target_relative = PurePosixPath(target_member)
    expected_pdf = target_relative.with_suffix(".pdf").as_posix()
    expected_synctex = {
        target_relative.with_suffix(".synctex").as_posix(),
        target_relative.with_suffix(".synctex.gz").as_posix(),
    }
    selected: dict[str, tuple[str, str]] = {}
    artifacts = manifest["artifacts"]
    assert isinstance(artifacts, list)
    for raw_reference in artifacts:
        reference = _require_exact_object(
            raw_reference, required={"kind", "source_member", "result_member"}
        )
        kind = reference["kind"]
        if not isinstance(kind, str) or kind not in {"pdf", "synctex"}:
            continue
        source_member = _validate_wire_member(reference["source_member"])
        result_member = _validate_wire_member(reference["result_member"])
        if not result_member.startswith(f"{FIXED_TEX_ARTIFACT_ROOT.as_posix()}/"):
            raise RequestRejected("artifact_mismatch")
        if kind == "pdf" and source_member != expected_pdf:
            raise RequestRejected("artifact_mismatch")
        if kind == "synctex" and source_member not in expected_synctex:
            raise RequestRejected("artifact_mismatch")
        if kind in selected:
            raise RequestRejected("artifact_mismatch")
        selected[kind] = (source_member, result_member)
    if set(selected) != {"pdf", "synctex"}:
        raise RequestRejected("artifact_mismatch")
    paths: dict[str, Path] = {}
    limits = {"pdf": MAX_TEX_PDF_BYTES, "synctex": MAX_TEX_SYNCTEX_BYTES}
    for kind, (source_member, result_member) in selected.items():
        payload = _read_member_at(
            artifact_job.job_fd,
            result_member,
            max_bytes=limits[kind],
        )
        destination = source_workspace.joinpath(*PurePosixPath(source_member).parts)
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _write_private_file(destination, payload)
        paths[kind] = destination
    return paths["pdf"], paths["synctex"]


def _validate_query_spelling(
    query: dict[str, object],
    *,
    execution_source_root: str,
    target_member: str,
) -> None:
    spelling = str(query["recorder_spelling"])
    recorded_root = Path(execution_source_root)
    recorded_cwd = recorded_root.joinpath(*PurePosixPath(target_member).parent.parts)
    raw_path = Path(spelling)
    candidate = raw_path if raw_path.is_absolute() else recorded_cwd / raw_path
    normalized = Path(os.path.normpath(candidate))
    try:
        relative = normalized.relative_to(recorded_root).as_posix()
    except ValueError as exc:
        raise RequestRejected("query_source_mismatch") from exc
    if relative != query["source_member"]:
        raise RequestRejected("query_source_mismatch")


def _recover_stale_spool(
    spool_root: Path,
    *,
    stale_after_seconds: float = STALE_JOB_SECONDS,
    now: float | None = None,
    active_job_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    """Remove abandoned input/result/work staging left across agent restarts."""

    selected_now = time.time() if now is None else now
    removed: list[str] = []
    for child in spool_root.iterdir():
        try:
            info = child.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
            continue
        name = child.name
        staging_match = _STAGING_JOB_RE.match(name)
        is_job = _JOB_ID_RE.fullmatch(name) is not None
        if not is_job and staging_match is None:
            continue
        if is_job:
            owning_job_id = name
        else:
            assert staging_match is not None
            owning_job_id = staging_match.group(1)
        if owning_job_id in active_job_ids:
            continue
        if selected_now - info.st_mtime >= stale_after_seconds:
            shutil.rmtree(child)
            removed.append(name)
            continue
        if not is_job:
            continue
        for staging in child.iterdir():
            try:
                staging_info = staging.lstat()
            except FileNotFoundError:
                continue
            if (
                staging.name.startswith(".result-")
                and stat.S_ISDIR(staging_info.st_mode)
                and not stat.S_ISLNK(staging_info.st_mode)
                and selected_now - staging_info.st_mtime >= stale_after_seconds
            ):
                shutil.rmtree(staging)
                removed.append(f"{name}/{staging.name}")
    return tuple(sorted(removed))


def _open_retained_directory(name: str, *, dir_fd: int) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(name, flags, dir_fd=dir_fd)
    if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise WireError("unsafe_spool_member")
    return descriptor


def retained_result_inventory(
    job_fd: int,
) -> tuple[set[str], set[PurePosixPath]]:
    """Return the exact file and directory inventory below ``result``."""

    members: set[str] = set()
    directories = {FIXED_RESULT_ROOT}

    def walk(directory_fd: int, prefix: PurePosixPath) -> None:
        for name in os.listdir(directory_fd):
            info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            member = prefix / name
            if stat.S_ISLNK(info.st_mode):
                raise WireError("unsafe_spool_member")
            if stat.S_ISDIR(info.st_mode):
                directories.add(member)
                child_fd = _open_retained_directory(name, dir_fd=directory_fd)
                try:
                    walk(child_fd, member)
                finally:
                    os.close(child_fd)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                members.add(member.as_posix())
            else:
                raise WireError("unsafe_spool_member")

    result_fd = _open_retained_directory(FIXED_RESULT_ROOT.name, dir_fd=job_fd)
    try:
        walk(result_fd, FIXED_RESULT_ROOT)
    finally:
        os.close(result_fd)
    return members, directories
