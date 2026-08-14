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
from .identifier import (
    ArxivIdentifier,
    InvalidArxivIdentifierError,
    is_compatible_exact_resolution,
    normalize_arxiv_identifier,
)
from .source_inspection import inspect_source_payload

__all__ = [
    "AcquiredArxivDocument",
    "ArtifactKind",
    "ArxivDownloadLimitError",
    "ArxivRedirectError",
    "ArxivIdentifier",
    "ArxivSourceFetch",
    "ArxivSourceMagicType",
    "ArxivSourceStatus",
    "ArxivTransportError",
    "InvalidArxivIdentifierError",
    "ResolvedArxivMetadata",
    "inspect_source_payload",
    "is_compatible_exact_resolution",
    "normalize_arxiv_identifier",
]
