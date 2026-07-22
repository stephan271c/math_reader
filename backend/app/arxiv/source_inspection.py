"""Bounded magic and archive inspection for optional arXiv source bytes."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import tarfile
import zlib

from app.arxiv.contracts import ArxivSourceMagicType


_GZIP_MAGIC = b"\x1f\x8b"
_TEX_MARKERS = (
    b"\\documentclass",
    b"\\begin{document}",
    b"\\newtheorem",
    b"\\begin{theorem}",
)


@dataclass(frozen=True, slots=True)
class SourceInspection:
    magic_type: ArxivSourceMagicType
    contains_tex: bool


def inspect_source_payload(
    payload: bytes,
    *,
    max_expanded_bytes: int,
    max_archive_members: int = 10_000,
) -> SourceInspection:
    """Classify source bytes without trusting names or response headers."""

    if payload.startswith(b"%PDF"):
        return SourceInspection(ArxivSourceMagicType.pdf, False)

    if _looks_like_tar(payload):
        return SourceInspection(
            ArxivSourceMagicType.tar,
            _tar_contains_tex(payload, max_archive_members=max_archive_members),
        )

    if payload.startswith(_GZIP_MAGIC):
        expanded = _bounded_gzip_decompress(
            payload,
            max_expanded_bytes=max_expanded_bytes,
        )
        if _looks_like_tar(expanded):
            return SourceInspection(
                ArxivSourceMagicType.gzip_tar,
                _tar_contains_tex(
                    expanded,
                    max_archive_members=max_archive_members,
                ),
            )
        return SourceInspection(
            ArxivSourceMagicType.gzip_tex,
            _looks_like_tex(expanded),
        )

    if _looks_like_tex(payload):
        return SourceInspection(ArxivSourceMagicType.tex, True)
    return SourceInspection(ArxivSourceMagicType.unknown, False)


def _bounded_gzip_decompress(payload: bytes, *, max_expanded_bytes: int) -> bytes:
    decoder = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
    expanded = decoder.decompress(payload, max_expanded_bytes + 1)
    if len(expanded) > max_expanded_bytes or decoder.unconsumed_tail:
        raise ValueError("source payload exceeds expanded inspection limit")
    expanded += decoder.flush(max_expanded_bytes + 1 - len(expanded))
    if len(expanded) > max_expanded_bytes:
        raise ValueError("source payload exceeds expanded inspection limit")
    if not decoder.eof:
        raise ValueError("source gzip payload is truncated")
    return expanded


def _looks_like_tar(payload: bytes) -> bool:
    return len(payload) >= 265 and payload[257:262] == b"ustar"


def _tar_contains_tex(payload: bytes, *, max_archive_members: int) -> bool:
    contains_tex = False
    try:
        with tarfile.open(fileobj=BytesIO(payload), mode="r:") as archive:
            for index, member in enumerate(archive):
                if index >= max_archive_members:
                    raise ValueError("source archive exceeds member inspection limit")
                if member.isfile() and member.name.lower().endswith(".tex"):
                    contains_tex = True
    except tarfile.TarError as exc:
        raise ValueError("source archive is malformed") from exc
    return contains_tex


def _looks_like_tex(payload: bytes) -> bool:
    sample = payload[:1_000_000].lstrip(b"\xef\xbb\xbf \t\r\n")
    return any(marker in sample for marker in _TEX_MARKERS)
