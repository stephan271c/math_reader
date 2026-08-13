"""Locally synchronized mathematical reference corpora."""

from app.references.chunking import build_reference_chunks
from app.references.contracts import (
    ParsedReferenceDocument,
    ReferenceChunkingConfig,
    ReferenceSearchChunk,
    ReferenceSection,
)
from app.references.models import ReferenceSource
from app.references.parsing import parse_reference_file

__all__ = [
    "ParsedReferenceDocument",
    "ReferenceChunkingConfig",
    "ReferenceSearchChunk",
    "ReferenceSection",
    "ReferenceSource",
    "build_reference_chunks",
    "parse_reference_file",
]
