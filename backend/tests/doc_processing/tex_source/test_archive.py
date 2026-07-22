from __future__ import annotations

import gzip
import io
from pathlib import Path
import tarfile

import pytest

from doc_processing.tex_source import ArchiveLimits, materialize_source_archive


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


def test_pdf_only_and_unknown_payloads_are_typed_outcomes(tmp_path: Path) -> None:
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
