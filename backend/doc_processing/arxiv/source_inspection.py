"""Bounded source magic and archive inspection shared by all arXiv workflows."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import tarfile
import zlib

from .contracts import ArxivSourceMagicType


_TEX_MARKERS = (b"\\documentclass", b"\\begin{document}", b"\\newtheorem")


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
    if payload.startswith(b"%PDF"):
        return SourceInspection(ArxivSourceMagicType.pdf, False)
    if _looks_like_tar(payload):
        return SourceInspection(
            ArxivSourceMagicType.tar,
            _tar_contains_tex(payload, max_archive_members),
        )
    if payload.startswith(b"\x1f\x8b"):
        expanded = _bounded_gzip(payload, max_expanded_bytes)
        if _looks_like_tar(expanded):
            return SourceInspection(
                ArxivSourceMagicType.gzip_tar,
                _tar_contains_tex(expanded, max_archive_members),
            )
        return SourceInspection(
            ArxivSourceMagicType.gzip_tex, _looks_like_tex(expanded)
        )
    if _looks_like_tex(payload):
        return SourceInspection(ArxivSourceMagicType.tex, True)
    return SourceInspection(ArxivSourceMagicType.unknown, False)


def _bounded_gzip(payload: bytes, limit: int) -> bytes:
    try:
        decoder = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
        expanded = decoder.decompress(payload, limit + 1)
        if len(expanded) > limit or decoder.unconsumed_tail:
            raise ValueError("source payload exceeds expanded inspection limit")
        expanded += decoder.flush(limit + 1 - len(expanded))
    except zlib.error as exc:
        raise ValueError("source gzip payload is malformed") from exc
    if len(expanded) > limit:
        raise ValueError("source payload exceeds expanded inspection limit")
    if not decoder.eof:
        raise ValueError("source gzip payload is truncated")
    if decoder.unused_data:
        raise ValueError("source gzip payload contains trailing members")
    return expanded


def _looks_like_tar(payload: bytes) -> bool:
    return len(payload) >= 265 and payload[257:262] == b"ustar"


def _tar_contains_tex(payload: bytes, limit: int) -> bool:
    found = False
    try:
        with tarfile.open(fileobj=BytesIO(payload), mode="r:") as archive:
            for index, member in enumerate(archive):
                if index >= limit:
                    raise ValueError("source archive exceeds member inspection limit")
                found = found or (
                    member.isfile() and member.name.lower().endswith(".tex")
                )
    except tarfile.TarError as exc:
        raise ValueError("source archive is malformed") from exc
    return found


def _looks_like_tex(payload: bytes) -> bool:
    sample = payload[:1_000_000].lstrip(b"\xef\xbb\xbf \t\r\n")
    return any(marker in sample for marker in _TEX_MARKERS)


__all__ = ["SourceInspection", "inspect_source_payload"]
