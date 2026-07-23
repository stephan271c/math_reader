"""Typed production-neutral arXiv acquisition contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
import hashlib

from .reference import ArxivReference


class ArtifactKind(StrEnum):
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


@dataclass(frozen=True, slots=True)
class ResolvedArxivMetadata:
    reference: ArxivReference
    title: str | None
    license_uri: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.reference, ArxivReference):
            raise ValueError("resolved arXiv metadata requires a canonical reference")
        if self.reference.requested_version is None:
            raise ValueError("resolved arXiv metadata must be exact-versioned")


@dataclass(frozen=True, slots=True)
class ArxivSourceFetch:
    status: ArxivSourceStatus
    diagnostic: str
    payload: bytes | None = None
    size_bytes: int | None = None
    sha256: str | None = None
    magic_type: ArxivSourceMagicType | None = None

    def __post_init__(self) -> None:
        facts = (self.payload, self.size_bytes, self.sha256, self.magic_type)
        if self.status is ArxivSourceStatus.downloaded:
            if any(value is None for value in facts):
                raise ValueError(
                    "downloaded arXiv source requires complete payload facts"
                )
            assert self.payload is not None
            if (
                self.size_bytes != len(self.payload)
                or self.sha256 != hashlib.sha256(self.payload).hexdigest()
                or self.magic_type not in _DOWNLOADED_MAGIC
            ):
                raise ValueError("downloaded arXiv source facts are inconsistent")
        elif any(value is not None for value in facts):
            raise ValueError("non-downloaded arXiv source cannot carry payload facts")

    @classmethod
    def downloaded(
        cls, payload: bytes, *, magic_type: ArxivSourceMagicType
    ) -> ArxivSourceFetch:
        return cls(
            status=ArxivSourceStatus.downloaded,
            diagnostic="source_downloaded",
            payload=payload,
            size_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            magic_type=magic_type,
        )

    @classmethod
    def unavailable(cls, diagnostic: str) -> ArxivSourceFetch:
        return cls(status=ArxivSourceStatus.unavailable, diagnostic=diagnostic)

    @classmethod
    def transient(cls, diagnostic: str) -> ArxivSourceFetch:
        return cls(status=ArxivSourceStatus.transient_failure, diagnostic=diagnostic)


@dataclass(frozen=True, slots=True)
class AcquiredArxivDocument:
    metadata: ResolvedArxivMetadata
    pdf_bytes: bytes
    source: ArxivSourceFetch


@dataclass(frozen=True, slots=True)
class HttpResult:
    status_code: int
    payload: bytes | None
    headers: Mapping[str, str]
    request_reference: ArxivReference | None = None


class ArxivAcquisitionError(Exception):
    pass


class ArxivDownloadLimitError(ArxivAcquisitionError):
    pass


class ArxivRedirectError(ArxivAcquisitionError):
    pass


class ArxivTransportError(ArxivAcquisitionError):
    pass


__all__ = [
    "AcquiredArxivDocument",
    "ArtifactKind",
    "ArxivAcquisitionError",
    "ArxivDownloadLimitError",
    "ArxivRedirectError",
    "ArxivSourceFetch",
    "ArxivSourceMagicType",
    "ArxivSourceStatus",
    "ArxivTransportError",
    "HttpResult",
    "ResolvedArxivMetadata",
]
