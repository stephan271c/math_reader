"""arXiv document acquisition domain helpers."""

from doc_processing.arxiv import (
    ArxivReference,
    InvalidArxivReferenceError,
    normalize_arxiv_reference,
)

__all__ = [
    "ArxivReference",
    "InvalidArxivReferenceError",
    "normalize_arxiv_reference",
]
