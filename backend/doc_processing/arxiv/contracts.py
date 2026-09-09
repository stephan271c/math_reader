"""Typed production-neutral arXiv acquisition contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
import hashlib

from .identifier import ArxivIdentifier


class ArtifactKind(StrEnum):
    abstract = "abstract"
    metadata = "metadata"
    pdf = "pdf"
    source = "source"


class ArxivSourceStatus(StrEnum):
    downloaded = "downloaded"
    unavailable = "unavailable"
    transient_failure = "transient_failure"


class ArxivSourceMagicType(StrEnum):
    gzip_tar = "gzip_tar"
    tar = "tar"
    gzip_tex = "gzip_tex"
    tex = "tex"
    pdf = "pdf"
    unknown = "unknown"


_DOWNLOADED_MAGIC = frozenset(
    {
        ArxivSourceMagicType.gzip_tar,
        ArxivSourceMagicType.tar,
        ArxivSourceMagicType.gzip_tex,
        ArxivSourceMagicType.tex,
    }
)
_MAX_SOURCE_DIAGNOSTIC_LENGTH = 255


@dataclass(frozen=True, slots=True)
class ResolvedArxivMetadata:
    identifier: ArxivIdentifier
    title: str | None
    license_uri: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.identifier, ArxivIdentifier):
            raise ValueError("resolved arXiv metadata requires a canonical identifier")
        if self.identifier.requested_version is None:
            raise ValueError("resolved arXiv metadata must be exact-versioned")


@dataclass(frozen=True, slots=True, init=False)
class ArxivSourceFetch:
    status: ArxivSourceStatus
    diagnostic: str
    payload: bytes | None = None
    size_bytes: int | None = None
    sha256: str | None = None
    magic_type: ArxivSourceMagicType | None = None

    def __init__(self) -> None:
        raise TypeError("use a named arXiv source outcome factory")

    @classmethod
    def _create(
        cls,
        *,
        status: ArxivSourceStatus,
        diagnostic: str,
        payload: bytes | None = None,
        size_bytes: int | None = None,
        sha256: str | None = None,
        magic_type: ArxivSourceMagicType | None = None,
    ) -> ArxivSourceFetch:
        if not isinstance(diagnostic, str) or not diagnostic:
            raise ValueError("arXiv source diagnostic must be a non-empty string")
        if len(diagnostic) > _MAX_SOURCE_DIAGNOSTIC_LENGTH:
            raise ValueError(
                "arXiv source diagnostic must be at most "
                f"{_MAX_SOURCE_DIAGNOSTIC_LENGTH} characters"
            )
        result = object.__new__(cls)
        object.__setattr__(result, "status", status)
        object.__setattr__(result, "diagnostic", diagnostic)
        object.__setattr__(result, "payload", payload)
        object.__setattr__(result, "size_bytes", size_bytes)
        object.__setattr__(result, "sha256", sha256)
        object.__setattr__(result, "magic_type", magic_type)
        return result

    @classmethod
    def downloaded(
        cls, payload: bytes, *, magic_type: ArxivSourceMagicType
    ) -> ArxivSourceFetch:
        if magic_type not in _DOWNLOADED_MAGIC:
            raise ValueError("downloaded arXiv source requires compilable TeX content")
        digest = hashlib.sha256(payload).hexdigest()
        return cls._create(
            status=ArxivSourceStatus.downloaded,
            diagnostic="source_downloaded",
            payload=payload,
            size_bytes=len(payload),
            sha256=digest,
            magic_type=magic_type,
        )

    @classmethod
    def unavailable(cls, diagnostic: str) -> ArxivSourceFetch:
        return cls._create(
            status=ArxivSourceStatus.unavailable,
            diagnostic=diagnostic,
        )

    @classmethod
    def transient(cls, diagnostic: str) -> ArxivSourceFetch:
        return cls._create(
            status=ArxivSourceStatus.transient_failure,
            diagnostic=diagnostic,
        )


@dataclass(frozen=True, slots=True)
class AcquiredArxivDocument:
    metadata: ResolvedArxivMetadata
    pdf_bytes: bytes
    pdf_byte_count: int
    pdf_sha256: str
    source: ArxivSourceFetch

    def __post_init__(self) -> None:
        if self.pdf_byte_count != len(self.pdf_bytes):
            raise ValueError("acquired arXiv PDF byte count does not match its payload")
        if (
            not isinstance(self.pdf_sha256, str)
            or len(self.pdf_sha256) != 64
            or self.pdf_sha256 != self.pdf_sha256.lower()
            or any(character not in "0123456789abcdef" for character in self.pdf_sha256)
        ):
            raise ValueError("acquired arXiv PDF digest must be lowercase SHA-256 hex")


@dataclass(frozen=True, slots=True)
class HttpResult:
    status_code: int
    payload: bytes | None
    headers: Mapping[str, str]
    request_identifier: ArxivIdentifier


class ArxivAcquisitionError(Exception):
    pass


class ArxivDownloadLimitError(ArxivAcquisitionError):
    pass


class ArxivRedirectError(ArxivAcquisitionError):
    pass


class ArxivUpstreamError(ArxivAcquisitionError):
    """An arXiv request failed or its response violated the expected contract."""


__all__ = [
    "AcquiredArxivDocument",
    "ArtifactKind",
    "ArxivAcquisitionError",
    "ArxivDownloadLimitError",
    "ArxivRedirectError",
    "ArxivSourceFetch",
    "ArxivSourceMagicType",
    "ArxivSourceStatus",
    "ArxivUpstreamError",
    "HttpResult",
    "ResolvedArxivMetadata",
]
