from __future__ import annotations

import gzip
from io import BytesIO
import tarfile

import pytest

from app.arxiv.contracts import ArxivSourceMagicType
from app.arxiv.source_inspection import inspect_source_payload


def _tar_payload(filename: str, content: bytes) -> bytes:
    output = BytesIO()
    with tarfile.open(fileobj=output, mode="w") as archive:
        info = tarfile.TarInfo(filename)
        info.size = len(content)
        archive.addfile(info, BytesIO(content))
    return output.getvalue()


@pytest.mark.parametrize(
    ("payload", "expected_type", "contains_tex"),
    [
        (b"\\documentclass{article}", ArxivSourceMagicType.tex, True),
        (
            gzip.compress(b"\\begin{document}hello"),
            ArxivSourceMagicType.gzip_tex,
            True,
        ),
        (b"%PDF-1.7\n", ArxivSourceMagicType.pdf, False),
        (b"<html>not source</html>", ArxivSourceMagicType.unknown, False),
    ],
)
def test_inspect_source_payload_classifies_non_archive_magic(
    payload: bytes,
    expected_type: ArxivSourceMagicType,
    contains_tex: bool,
) -> None:
    result = inspect_source_payload(payload, max_expanded_bytes=1024)

    assert result.magic_type is expected_type
    assert result.contains_tex is contains_tex


def test_inspect_source_payload_finds_tex_in_tar_and_gzip_tar() -> None:
    tar_payload = _tar_payload("paper/main.tex", b"plain text is enough by name")

    tar_result = inspect_source_payload(
        tar_payload,
        max_expanded_bytes=len(tar_payload) + 1,
    )
    gzip_result = inspect_source_payload(
        gzip.compress(tar_payload),
        max_expanded_bytes=len(tar_payload) + 1,
    )

    assert tar_result.magic_type is ArxivSourceMagicType.tar
    assert tar_result.contains_tex is True
    assert gzip_result.magic_type is ArxivSourceMagicType.gzip_tar
    assert gzip_result.contains_tex is True


def test_inspect_source_payload_rejects_expansion_over_limit() -> None:
    payload = gzip.compress(b"\\documentclass{article}" * 100)

    with pytest.raises(ValueError, match="expanded inspection limit"):
        inspect_source_payload(payload, max_expanded_bytes=10)


def test_inspect_source_payload_rejects_truncated_gzip() -> None:
    payload = gzip.compress(b"\\documentclass{article}")[:-4]

    with pytest.raises(ValueError, match="truncated"):
        inspect_source_payload(payload, max_expanded_bytes=1024)


def test_inspect_source_payload_bounds_archive_members() -> None:
    payload = _tar_payload("README", b"not TeX")

    with pytest.raises(ValueError, match="member inspection limit"):
        inspect_source_payload(
            payload,
            max_expanded_bytes=len(payload),
            max_archive_members=0,
        )
