"""Canonical production-neutral arXiv identity and source contracts."""

from .contracts import (
    AcquiredArxivDocument,
    ArtifactKind,
    ArxivDownloadLimitError,
    ArxivRedirectError,
    ArxivSourceFetch,
    ArxivSourceMagicType,
    ArxivSourceStatus,
    ArxivTransportError,
    ResolvedArxivMetadata,
)
from .reference import (
    ArxivReference,
    InvalidArxivReferenceError,
    is_compatible_exact_resolution,
    normalize_arxiv_reference,
)
from .source_inspection import inspect_source_payload

__all__ = [
    "AcquiredArxivDocument",
    "ArtifactKind",
    "ArxivDownloadLimitError",
    "ArxivRedirectError",
    "ArxivReference",
    "ArxivSourceFetch",
    "ArxivSourceMagicType",
    "ArxivSourceStatus",
    "ArxivTransportError",
    "InvalidArxivReferenceError",
    "ResolvedArxivMetadata",
    "inspect_source_payload",
    "is_compatible_exact_resolution",
    "normalize_arxiv_reference",
]
