"""Canonical production-neutral arXiv acquisition package."""

from .acquisition import AcquisitionPolicy, ArxivAcquisitionClient, ArxivRequestGate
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
    normalize_arxiv_reference,
)
from .source_inspection import inspect_source_payload

__all__ = [
    "AcquiredArxivDocument",
    "AcquisitionPolicy",
    "ArtifactKind",
    "ArxivAcquisitionClient",
    "ArxivDownloadLimitError",
    "ArxivRedirectError",
    "ArxivReference",
    "ArxivRequestGate",
    "ArxivSourceFetch",
    "ArxivSourceMagicType",
    "ArxivSourceStatus",
    "ArxivTransportError",
    "InvalidArxivReferenceError",
    "ResolvedArxivMetadata",
    "inspect_source_payload",
    "normalize_arxiv_reference",
]
