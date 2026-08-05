"""Bounded, path-safe materialization of TeX source payloads."""

from __future__ import annotations

import gzip
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from typing import BinaryIO, Literal, Protocol

from .contracts import (
    ArchiveLimits,
    ArchiveMaterializationResult,
    TexSourceDiagnostic,
)


_COPY_CHUNK_BYTES = 64 * 1024
_TEX_HINTS = (b"\\documentclass", b"\\begin{document}", b"\\input", b"\\section")


class _ArchiveRejected(Exception):
    def __init__(self, message: str, *, code: str) -> None:
        self.code = code
        super().__init__(message)


class _ReadableBytes(Protocol):
    def read(self, size: int = -1, /) -> bytes: ...


def _safe_relative_path(raw_name: str, limits: ArchiveLimits) -> Path:
    if not raw_name or "\x00" in raw_name or "\\" in raw_name:
        raise _ArchiveRejected(
            "archive contains an invalid source path",
            code="archive_security_rejected",
        )
    if len(raw_name) > limits.max_path_length:
        raise _ArchiveRejected(
            "archive source path exceeds the path-length limit",
            code="archive_resource_rejected",
        )
    posix_path = PurePosixPath(raw_name)
    if posix_path.is_absolute() or any(part == ".." for part in posix_path.parts):
        raise _ArchiveRejected(
            "archive contains an absolute or parent-traversal path",
            code="archive_security_rejected",
        )
    clean_parts = tuple(part for part in posix_path.parts if part not in {"", "."})
    if not clean_parts:
        raise _ArchiveRejected(
            "archive contains an empty source path",
            code="archive_malformed",
        )
    if len(clean_parts) > limits.max_path_depth:
        raise _ArchiveRejected(
            "archive source path exceeds the depth limit",
            code="archive_resource_rejected",
        )
    return Path(*clean_parts)


def _copy_bounded(
    source: _ReadableBytes,
    destination: BinaryIO,
    *,
    max_file_bytes: int,
    remaining_total_bytes: int,
) -> int:
    written = 0
    while True:
        chunk = source.read(min(_COPY_CHUNK_BYTES, remaining_total_bytes - written + 1))
        if not chunk:
            return written
        written += len(chunk)
        if written > max_file_bytes:
            raise _ArchiveRejected(
                "archive member exceeds the individual-file limit",
                code="archive_resource_rejected",
            )
        if written > remaining_total_bytes:
            raise _ArchiveRejected(
                "archive exceeds the expanded-byte limit",
                code="archive_resource_rejected",
            )
        destination.write(chunk)


def _check_ratio(expanded: int, compressed: int, limits: ArchiveLimits) -> None:
    denominator = max(compressed, 1)
    if expanded / denominator > limits.max_compression_ratio:
        raise _ArchiveRejected(
            "archive exceeds the compression-ratio limit",
            code="archive_resource_rejected",
        )


def _materialize_tar(
    archive_path: Path,
    destination: Path,
    limits: ArchiveLimits,
    *,
    mode: Literal["r:gz", "r:"],
) -> tuple[int, int]:
    expanded = 0
    file_count = 0
    with tarfile.open(archive_path, mode) as archive:
        members = archive.getmembers()
        if len(members) > limits.max_file_count:
            raise _ArchiveRejected(
                "archive exceeds the member-count limit",
                code="archive_resource_rejected",
            )
        declared_expanded = 0
        for member in members:
            relative = _safe_relative_path(member.name, limits)
            if member.isdir():
                continue
            if not member.isreg():
                raise _ArchiveRejected(
                    f"archive member is not a regular file: {relative.as_posix()}",
                    code="archive_security_rejected",
                )
            file_count += 1
            if file_count > limits.max_file_count:
                raise _ArchiveRejected(
                    "archive exceeds the file-count limit",
                    code="archive_resource_rejected",
                )
            if member.size < 0 or member.size > limits.max_file_bytes:
                raise _ArchiveRejected(
                    f"archive member exceeds the individual-file limit: {relative.as_posix()}",
                    code="archive_resource_rejected",
                )
            declared_expanded += member.size
            if declared_expanded > limits.max_expanded_bytes:
                raise _ArchiveRejected(
                    "archive exceeds the expanded-byte limit",
                    code="archive_resource_rejected",
                )

        _check_ratio(declared_expanded, archive_path.stat().st_size, limits)
        for member in members:
            if member.isdir():
                continue
            relative = _safe_relative_path(member.name, limits)
            output = destination / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            member_stream = archive.extractfile(member)
            if member_stream is None:
                raise _ArchiveRejected(
                    f"archive member could not be read: {relative.as_posix()}",
                    code="archive_malformed",
                )
            with member_stream, output.open("xb") as target:
                written = _copy_bounded(
                    member_stream,
                    target,
                    max_file_bytes=limits.max_file_bytes,
                    remaining_total_bytes=limits.max_expanded_bytes - expanded,
                )
            if written != member.size:
                raise _ArchiveRejected(
                    f"archive member size did not match its header: {relative.as_posix()}",
                    code="archive_malformed",
                )
            expanded += written
    return expanded, file_count


def _single_file_name(
    archive_path: Path,
    content_prefix: bytes,
    *,
    tex_payload: bool | None = None,
) -> str:
    name = archive_path.name
    for suffix in (".tar.gz", ".tgz", ".gz"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    candidate = name.strip(". ")
    if not candidate or len(candidate) > 240:
        candidate = "source"
    is_tex = (
        any(hint in content_prefix for hint in _TEX_HINTS)
        if tex_payload is None
        else tex_payload
    )
    if is_tex and not candidate.endswith(".tex"):
        candidate = f"{candidate}.tex"
    return candidate


def _contains_tex_hint(archive_path: Path) -> bool:
    """Scan one already-size-bounded plain payload for a strong TeX marker."""

    overlap = max(len(hint) for hint in _TEX_HINTS) - 1
    tail = b""
    with archive_path.open("rb") as source:
        while chunk := source.read(_COPY_CHUNK_BYTES):
            searchable = tail + chunk
            if any(hint in searchable for hint in _TEX_HINTS):
                return True
            tail = searchable[-overlap:]
    return False


def _materialize_gzip_file(
    archive_path: Path,
    destination: Path,
    limits: ArchiveLimits,
) -> tuple[int, int, str]:
    with gzip.open(archive_path, "rb") as source:
        prefix = source.read(4096)
        output_name = _single_file_name(archive_path, prefix, tex_payload=False)
        relative = _safe_relative_path(output_name, limits)
        output = destination / relative
        with output.open("xb") as target:
            target.write(prefix)
            if len(prefix) > limits.max_file_bytes:
                raise _ArchiveRejected(
                    "gzip payload exceeds the individual-file limit",
                    code="archive_resource_rejected",
                )
            remainder = _copy_bounded(
                source,
                target,
                max_file_bytes=limits.max_file_bytes - len(prefix),
                remaining_total_bytes=limits.max_expanded_bytes - len(prefix),
            )
    expanded = len(prefix) + remainder
    _check_ratio(expanded, archive_path.stat().st_size, limits)
    if not _contains_tex_hint(output):
        return expanded, 1, "gzipped_file"
    tex_output_name = _single_file_name(archive_path, prefix, tex_payload=True)
    if tex_output_name != output_name:
        tex_relative = _safe_relative_path(tex_output_name, limits)
        output.rename(destination / tex_relative)
    return expanded, 1, "gzipped_tex"


def _materialize_plain_tex(
    archive_path: Path,
    destination: Path,
    limits: ArchiveLimits,
    *,
    tex_payload: bool | None = None,
) -> tuple[int, int]:
    with archive_path.open("rb") as source:
        prefix = source.read(4096)
        output_name = _single_file_name(
            archive_path,
            prefix,
            tex_payload=tex_payload,
        )
        relative = _safe_relative_path(output_name, limits)
        with (destination / relative).open("xb") as target:
            if len(prefix) > limits.max_file_bytes:
                raise _ArchiveRejected(
                    "plain TeX exceeds the individual-file limit",
                    code="archive_resource_rejected",
                )
            if len(prefix) > limits.max_expanded_bytes:
                raise _ArchiveRejected(
                    "archive exceeds the expanded-byte limit",
                    code="archive_resource_rejected",
                )
            target.write(prefix)
            remainder = _copy_bounded(
                source,
                target,
                max_file_bytes=limits.max_file_bytes - len(prefix),
                remaining_total_bytes=limits.max_expanded_bytes - len(prefix),
            )
    written = len(prefix) + remainder
    return written, 1


def _clean_failed_destination(destination: Path, *, created: bool) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    if not created:
        destination.mkdir(parents=True, exist_ok=True)


def materialize_source_archive(
    archive_path: Path,
    destination: Path,
    *,
    limits: ArchiveLimits | None = None,
) -> ArchiveMaterializationResult:
    """Materialize an archive into a fresh directory without trusting its suffix."""

    effective_limits = limits or ArchiveLimits()
    archive_path = archive_path.resolve()
    compressed_bytes = archive_path.stat().st_size if archive_path.is_file() else 0
    if not archive_path.is_file():
        return ArchiveMaterializationResult(
            status="unavailable",
            source_root=None,
            format="missing",
            compressed_bytes=0,
            diagnostics=(
                TexSourceDiagnostic(
                    code="archive_missing",
                    message="source archive is not an available regular file",
                    severity="error",
                ),
            ),
        )
    if compressed_bytes > effective_limits.max_compressed_bytes:
        return ArchiveMaterializationResult(
            status="invalid",
            source_root=None,
            format="oversized",
            compressed_bytes=compressed_bytes,
            diagnostics=(
                TexSourceDiagnostic(
                    code="compressed_size_limit",
                    message="source archive exceeds the compressed-byte limit",
                    severity="error",
                ),
            ),
        )
    if destination.exists() and any(destination.iterdir()):
        return ArchiveMaterializationResult(
            status="invalid",
            source_root=None,
            format="destination_not_empty",
            compressed_bytes=compressed_bytes,
            diagnostics=(
                TexSourceDiagnostic(
                    code="destination_not_empty",
                    message="archive destination must be empty",
                    severity="error",
                ),
            ),
        )

    created = not destination.exists()
    destination.mkdir(parents=True, exist_ok=True)
    try:
        with archive_path.open("rb") as source:
            header = source.read(4096)
        if header.startswith(b"%PDF"):
            _clean_failed_destination(destination, created=created)
            return ArchiveMaterializationResult(
                status="unavailable",
                source_root=None,
                format="pdf",
                compressed_bytes=compressed_bytes,
                diagnostics=(
                    TexSourceDiagnostic(
                        code="pdf_only",
                        message="source payload is a PDF rather than TeX source",
                    ),
                ),
            )

        if header.startswith(b"\x1f\x8b"):
            try:
                expanded, count = _materialize_tar(
                    archive_path, destination, effective_limits, mode="r:gz"
                )
                source_format = "tar.gz"
            except tarfile.ReadError:
                expanded, count, source_format = _materialize_gzip_file(
                    archive_path, destination, effective_limits
                )
        elif tarfile.is_tarfile(archive_path):
            expanded, count = _materialize_tar(
                archive_path, destination, effective_limits, mode="r:"
            )
            source_format = "tar"
        elif any(hint in header for hint in _TEX_HINTS) or _contains_tex_hint(
            archive_path
        ):
            expanded, count = _materialize_plain_tex(
                archive_path,
                destination,
                effective_limits,
                tex_payload=True,
            )
            source_format = "tex"
        else:
            raise _ArchiveRejected(
                "source payload has an unknown format",
                code="archive_malformed",
            )

        return ArchiveMaterializationResult(
            status="available",
            source_root=destination,
            format=source_format,
            compressed_bytes=compressed_bytes,
            expanded_bytes=expanded,
            file_count=count,
        )
    except _ArchiveRejected as exc:
        _clean_failed_destination(destination, created=created)
        return ArchiveMaterializationResult(
            status="invalid",
            source_root=None,
            format="invalid",
            compressed_bytes=compressed_bytes,
            diagnostics=(
                TexSourceDiagnostic(
                    code=exc.code,
                    message=str(exc),
                    severity="error",
                ),
            ),
        )
    except (OSError, EOFError, gzip.BadGzipFile, tarfile.TarError) as exc:
        _clean_failed_destination(destination, created=created)
        return ArchiveMaterializationResult(
            status="invalid",
            source_root=None,
            format="invalid",
            compressed_bytes=compressed_bytes,
            diagnostics=(
                TexSourceDiagnostic(
                    code="archive_malformed",
                    message=str(exc),
                    severity="error",
                ),
            ),
        )


__all__ = ["materialize_source_archive"]
