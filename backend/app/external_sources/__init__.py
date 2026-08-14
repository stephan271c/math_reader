"""Locally synchronized mathematical external-source corpora."""

from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.contracts import (
    ParsedExternalSourceDocument,
    ExternalSourceChunkingConfig,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
)
from app.external_sources.models import ExternalSource
from app.external_sources.parsing import parse_external_source_file

__all__ = [
    "ParsedExternalSourceDocument",
    "ExternalSourceChunkingConfig",
    "ExternalSourceSearchChunk",
    "ExternalSourceSection",
    "ExternalSource",
    "build_external_source_chunks",
    "parse_external_source_file",
]
