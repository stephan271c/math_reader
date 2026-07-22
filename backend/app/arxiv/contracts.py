"""Typed arXiv acquisition values shared by HTTP and persistence boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from app.arxiv.reference import ArxivReference


class ArxivSourceStatus(StrEnum):
    """Persisted outcome of the optional exact-version source request."""

    downloaded = "downloaded"
    unavailable = "unavailable"
    transient_failure = "transient_failure"


class ArxivSourceMagicType(StrEnum):
    """Content-derived source payload classification."""

    gzip_tar = "gzip_tar"
    tar = "tar"
    gzip_tex = "gzip_tex"
    tex = "tex"
    pdf = "pdf"
    unknown = "unknown"


@dataclass(frozen=True, slots=True)
class ResolvedArxivMetadata:
    """One API entry pinned to an exact arXiv version."""

    reference: ArxivReference
    title: str | None
    license_uri: str | None


@dataclass(frozen=True, slots=True)
class ArxivSourceFetch:
    """Bounded optional source acquisition result."""

    status: ArxivSourceStatus
    diagnostic: str
    payload: bytes | None = None
    size_bytes: int | None = None
    sha256: str | None = None
    magic_type: ArxivSourceMagicType | None = None


@dataclass(frozen=True, slots=True)
class AcquiredArxivDocument:
    """Exact-version metadata, required PDF, and optional source outcome."""

    metadata: ResolvedArxivMetadata
    pdf_bytes: bytes
    source: ArxivSourceFetch
