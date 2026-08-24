from __future__ import annotations

import gzip
import io
from pathlib import Path
import tarfile

import pytest

from doc_processing.tex_source import (
    ArchiveLimits,
    ArchiveMaterializationResult,
    TexSourceDiagnostic,
    materialize_source_archive,
)
from doc_processing.tex_source.archive import _materialize_plain_tex


def _tar_payload(tmp_path: Path, files: dict[str, bytes]) -> Path:
    inputs = tmp_path / "inputs"
    inputs.mkdir(parents=True)
    for relative, payload in files.items():
        path = inputs / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    archive = tmp_path / "source.bin"
    with tarfile.open(archive, "w:gz") as output:
        for relative in files:
            output.add(inputs / relative, arcname=relative)
    return archive


def _materialization_result(**overrides: object) -> ArchiveMaterializationResult:
    values: dict[str, object] = {
        "status": "available",
        "source_root": Path("source"),
        "format": "tar.gz",
        "compressed_bytes": 0,
        "expanded_bytes": 0,
        "file_count": 0,
        "diagnostics": (),
    }
    values.update(overrides)
    return ArchiveMaterializationResult(**values)  # type: ignore[arg-type]


def test_materialization_result_rejects_unknown_status() -> None:
    with pytest.raises(ValueError, match="unknown archive materialization status"):
        _materialization_result(status="unknown")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("compressed_bytes", True),
        ("expanded_bytes", True),
        ("file_count", True),
        ("compressed_bytes", -1),
        ("compressed_bytes", 1.5),
        ("compressed_bytes", "1"),
    ],
)
def test_materialization_result_rejects_invalid_counts(
    field: str, value: object
) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        _materialization_result(**{field: value})


@pytest.mark.parametrize(
    ("status", "source_root"),
    [("available", None), ("unavailable", Path("source")), ("invalid", Path("source"))],
)
def test_materialization_result_rejects_root_status_contradictions(
    status: str, source_root: Path | None
) -> None:
    with pytest.raises(ValueError, match="exactly one source root"):
        _materialization_result(status=status, source_root=source_root)


@pytest.mark.parametrize("archive_format", ["", " ", "tar gzip", 1])
def test_materialization_result_requires_format_token(archive_format: object) -> None:
    with pytest.raises(ValueError, match="format"):
        _materialization_result(format=archive_format)


def test_materialization_result_bounds_diagnostics() -> None:
    diagnostic = TexSourceDiagnostic(code="fixture", message="bounded")
    with pytest.raises(ValueError, match="diagnostics"):
        _materialization_result(diagnostics=(diagnostic, diagnostic))


def test_materialization_result_accepts_zero_sized_available_archive() -> None:
    result = _materialization_result()

    assert result.available is True
    assert result.expanded_bytes == 0
    assert result.file_count == 0


def test_materializes_magic_detected_tar_and_single_gzip(tmp_path: Path) -> None:
    archive = _tar_payload(
        tmp_path,
        {"main.tex": rb"\documentclass{article}\begin{document}x\end{document}"},
    )
    tar_result = materialize_source_archive(archive, tmp_path / "tar-output")
    assert tar_result.status == "available"
    assert tar_result.format == "tar.gz"
    assert (tmp_path / "tar-output" / "main.tex").is_file()

    single = tmp_path / "single.data"
    with gzip.open(single, "wb") as output:
        output.write(rb"\documentclass{article}\begin{document}x\end{document}")
    gzip_result = materialize_source_archive(single, tmp_path / "gzip-output")
    assert gzip_result.status == "available"
    assert gzip_result.format == "gzipped_tex"
    assert next((tmp_path / "gzip-output").iterdir()).suffix == ".tex"


def test_materializes_plain_tex_uncompressed_tar_and_empty_tar(tmp_path: Path) -> None:
    plain = tmp_path / "plain-source"
    plain.write_bytes(rb"\documentclass{article}\begin{document}x\end{document}")
    plain_result = materialize_source_archive(plain, tmp_path / "plain-output")
    assert plain_result.status == "available"
    assert plain_result.format == "tex"

    tar_path = tmp_path / "source.tar"
    with tarfile.open(tar_path, "w") as archive:
        member = tarfile.TarInfo("main.tex")
        member.size = 0
        archive.addfile(member, io.BytesIO())
    tar_result = materialize_source_archive(tar_path, tmp_path / "tar-output")
    assert tar_result.status == "available"
    assert tar_result.format == "tar"
    assert tar_result.expanded_bytes == 0
    assert tar_result.file_count == 1

    empty_tar = tmp_path / "empty.tar"
    with tarfile.open(empty_tar, "w"):
        pass
    empty_result = materialize_source_archive(empty_tar, tmp_path / "empty-output")
    assert empty_result.status == "available"
    assert empty_result.expanded_bytes == 0
    assert empty_result.file_count == 0


def test_plain_tex_materialization_uses_one_source_stream(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "plain-source"
    payload = rb"\documentclass{article}\begin{document}x\end{document}"
    source.write_bytes(payload)
    destination = tmp_path / "output"
    destination.mkdir()
    source_opens = 0
    original_open = Path.open

    def counted_open(path: Path, *args, **kwargs):
        nonlocal source_opens
        if path == source and (not args or args[0] == "rb"):
            source_opens += 1
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counted_open)

    written, file_count = _materialize_plain_tex(
        source,
        destination,
        ArchiveLimits(),
    )

    assert written == len(payload)
    assert file_count == 1
    assert source_opens == 1


def test_plain_tex_hint_beyond_prefix_is_admitted_without_weakening_unknowns(
    tmp_path: Path,
) -> None:
    source = tmp_path / "long-preamble-source"
    source.write_bytes(
        b"%"
        + b"x" * 5000
        + b"\n\\documentclass{article}\\begin{document}x\\end{document}"
    )

    result = materialize_source_archive(source, tmp_path / "output")

    assert result.status == "available"
    assert result.format == "tex"
    materialized = next((tmp_path / "output").iterdir())
    assert materialized.suffix == ".tex"
    assert materialized.read_bytes() == source.read_bytes()

    unknown = tmp_path / "long-unknown"
    unknown.write_bytes(b"x" * 5000)
    rejected = materialize_source_archive(unknown, tmp_path / "unknown-output")
    assert rejected.status == "invalid"
    assert not (tmp_path / "unknown-output").exists()


def test_gzip_tex_hint_beyond_prefix_is_admitted_as_tex(tmp_path: Path) -> None:
    payload = (
        b"%"
        + b"x" * 5000
        + b"\n\\documentclass{article}\\begin{document}x\\end{document}"
    )
    source = tmp_path / "source-artifact"
    with gzip.open(source, "wb") as output:
        output.write(payload)

    result = materialize_source_archive(source, tmp_path / "output")

    assert result.status == "available"
    assert result.format == "gzipped_tex"
    materialized = next((tmp_path / "output").iterdir())
    assert materialized.suffix == ".tex"
    assert materialized.read_bytes() == payload


def test_plain_tex_retains_expanded_limit_cleanup(tmp_path: Path) -> None:
    source = tmp_path / "plain-source"
    source.write_bytes(rb"\documentclass{article}\begin{document}x\end{document}")
    destination = tmp_path / "output"

    result = materialize_source_archive(
        source,
        destination,
        limits=ArchiveLimits(max_expanded_bytes=16),
    )

    assert result.status == "invalid"
    assert result.diagnostics[0].code == "archive_resource_rejected"
    assert not destination.exists()


def test_pdf_only_and_unknown_payloads_are_typed_outcomes(tmp_path: Path) -> None:
    missing = materialize_source_archive(
        tmp_path / "missing", tmp_path / "missing-output"
    )
    assert missing.status == "unavailable"
    assert missing.source_root is None

    pdf = tmp_path / "source"
    pdf.write_bytes(b"%PDF-1.7 source-only")
    assert materialize_source_archive(pdf, tmp_path / "pdf-output").status == (
        "unavailable"
    )

    unknown = tmp_path / "unknown"
    unknown.write_bytes(b"not a source archive")
    result = materialize_source_archive(unknown, tmp_path / "unknown-output")
    assert result.status == "invalid"
    assert not (tmp_path / "unknown-output").exists()


def test_archive_rejects_traversal_links_and_expansion_limits(tmp_path: Path) -> None:
    traversal = tmp_path / "traversal.tar.gz"
    payload = tmp_path / "payload.tex"
    payload.write_text("x", encoding="utf-8")
    with tarfile.open(traversal, "w:gz") as output:
        output.add(payload, arcname="../escape.tex")
    result = materialize_source_archive(traversal, tmp_path / "traversal-output")
    assert result.status == "invalid"
    assert not (tmp_path / "escape.tex").exists()

    link_archive = tmp_path / "link.tar.gz"
    with tarfile.open(link_archive, "w:gz") as output:
        info = tarfile.TarInfo("link.tex")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        output.addfile(info)
    assert (
        materialize_source_archive(link_archive, tmp_path / "link-output").status
        == "invalid"
    )

    oversized = _tar_payload(tmp_path / "oversized", {"main.tex": b"x" * 32})
    limited = materialize_source_archive(
        oversized,
        tmp_path / "limited-output",
        limits=ArchiveLimits(max_file_bytes=16),
    )
    assert limited.status == "invalid"


@pytest.mark.parametrize(
    ("name", "member_type"),
    [
        pytest.param("/absolute.tex", tarfile.REGTYPE, id="absolute-path"),
        pytest.param("device.tex", tarfile.CHRTYPE, id="device"),
        pytest.param("pipe.tex", tarfile.FIFOTYPE, id="fifo"),
        pytest.param("hardlink.tex", tarfile.LNKTYPE, id="hard-link"),
    ],
)
def test_archive_rejects_absolute_and_non_regular_members(
    tmp_path: Path, name: str, member_type: bytes
) -> None:
    archive_path = tmp_path / "hostile.tar"
    with tarfile.open(archive_path, "w") as archive:
        member = tarfile.TarInfo(name)
        member.type = member_type
        if member_type == tarfile.REGTYPE:
            member.size = 0
        elif member_type == tarfile.LNKTYPE:
            member.linkname = "target.tex"
        archive.addfile(member)

    result = materialize_source_archive(archive_path, tmp_path / "output")

    assert result.status == "invalid"
    assert not (tmp_path / "output").exists()


def test_archive_enforces_compressed_count_depth_and_ratio_limits(
    tmp_path: Path,
) -> None:
    archive = _tar_payload(
        tmp_path / "limits",
        {"one.tex": b"x", "deep/path/two.tex": b"x" * 4_096},
    )

    assert (
        materialize_source_archive(
            archive,
            tmp_path / "compressed",
            limits=ArchiveLimits(max_compressed_bytes=1),
        ).status
        == "invalid"
    )
    assert (
        materialize_source_archive(
            archive,
            tmp_path / "count",
            limits=ArchiveLimits(max_file_count=1),
        ).status
        == "invalid"
    )
    assert (
        materialize_source_archive(
            archive,
            tmp_path / "depth",
            limits=ArchiveLimits(max_path_depth=2),
        ).status
        == "invalid"
    )
    assert (
        materialize_source_archive(
            archive,
            tmp_path / "ratio",
            limits=ArchiveLimits(max_compression_ratio=1.01),
        ).status
        == "invalid"
    )


def test_failed_archive_restores_preexisting_empty_destination(tmp_path: Path) -> None:
    archive = tmp_path / "duplicate.tar"
    with tarfile.open(archive, "w") as output:
        for _ in range(2):
            member = tarfile.TarInfo("duplicate.tex")
            member.size = 1
            output.addfile(member, io.BytesIO(b"x"))
    destination = tmp_path / "output"
    destination.mkdir()

    result = materialize_source_archive(archive, destination)

    assert result.status == "invalid"
    assert destination.is_dir()
    assert list(destination.iterdir()) == []
