"""Typed payload contracts for model-visible PDF chat tools.

Tool functions serialize some shapes as JSON content and return others as UI
artifacts. Model-facing line numbers are one-indexed unless named otherwise.
"""

from __future__ import annotations

from typing import Literal, TypedDict

from app.chat.context.model_document_status import ModelDocumentStatus
from app.documents.regions import CitationPreferredTarget
from app.statement_index.types import (
    StatementSearchSourceArtifact as _StatementSearchSourceArtifact,
)


class ProjectDocumentToolResult(TypedDict):
    """Project document summary used by the model to choose tool targets."""

    id: str
    title: str
    status: ModelDocumentStatus


class ProjectDocumentsToolResult(TypedDict):
    """Bounded document discovery result with no unsupported continuation."""

    documents: list[ProjectDocumentToolResult]
    truncated: bool


class ReadFileResult(TypedDict):
    """Bounded OCR markdown window with one-indexed source-line pagination."""

    document_id: str
    title: str
    content_type: Literal["ocr_markdown"]
    line_numbering: Literal["1-indexed"]
    offset: int
    limit: int
    total_lines: int
    start_line: int
    end_line: int
    has_more: bool
    next_offset: int | None
    truncated_by: Literal["line_limit", "total_chars"] | None
    text: str


class RetrievalMarkdownLocation(TypedDict):
    """Retrieval markdown span with one-indexed lines and zero-based offsets."""

    start_line: int | None
    end_line: int | None
    start_offset: int | None
    end_offset: int | None


class RetrievalModelStatementContextResult(TypedDict):
    """Compact statement context nested under a retrieved chunk."""

    name: str
    references: list[str]
    used_by: list[str]


class RetrievalModelResult(TypedDict):
    """Model-facing retrieval hit joined to artifacts by citation/source refs."""

    document_id: str
    document_title: str
    document_ref: str
    chunk_id: str
    source_ref: str
    citation_id: str
    score: float
    text: str
    markdown_location: RetrievalMarkdownLocation
    statements: list[RetrievalModelStatementContextResult]


class RetrievalArtifactSource(TypedDict):
    """Compact UI source payload for one retrieved chunk."""

    citationId: str
    sourceRef: str
    documentId: str
    title: str
    chunkId: str
    target: CitationPreferredTarget | None
    snippet: str | None


class RetrievalSourceArtifact(TypedDict):
    """Artifact paired with retrieval content; consumed by chat clients."""

    sources: list[RetrievalArtifactSource]


# Keep this union aligned with registered tools that return UI artifacts.
ToolArtifact = RetrievalSourceArtifact | _StatementSearchSourceArtifact


__all__ = [
    "ProjectDocumentToolResult",
    "ProjectDocumentsToolResult",
    "ReadFileResult",
    "CitationPreferredTarget",
    "RetrievalArtifactSource",
    "RetrievalMarkdownLocation",
    "RetrievalModelResult",
    "RetrievalModelStatementContextResult",
    "RetrievalSourceArtifact",
    "ToolArtifact",
]
