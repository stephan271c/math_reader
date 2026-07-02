"""Typed payload contracts for model-visible PDF chat tools.

Tool functions serialize some shapes as JSON content and return others as UI
artifacts. Model-facing line numbers are one-indexed unless named otherwise.
"""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from app.chat.context.model_document_status import ModelDocumentStatus
from app.documents.regions import AppLineRegionPayload, AppPdfRegionPayload
from app.statement_index.types import (
    StatementSearchSourceArtifact as _StatementSearchSourceArtifact,
)


class ProjectDocumentToolResult(TypedDict):
    """Project document summary used by the model to choose tool targets."""

    id: str
    title: str
    status: ModelDocumentStatus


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


class RetrievalStatementMarkdownLocation(TypedDict):
    """Statement span embedded in retrieval context; offsets may be omitted."""

    start_line: int | None
    end_line: int | None
    start_offset: NotRequired[int | None]
    end_offset: NotRequired[int | None]


class RetrievalModelStatementContextResult(TypedDict):
    """Compact statement context nested under a retrieved chunk."""

    name: str
    statement_type: str | None
    author_label: str | None
    system_number: str | None
    statement: str
    proof: str | None
    reference_names: list[str]
    used_by_names: list[str]
    markdown_location: RetrievalStatementMarkdownLocation
    proof_markdown_location: RetrievalStatementMarkdownLocation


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
    """UI source payload for highlighting a retrieved chunk."""

    sourceId: str
    sourceRef: str
    documentId: str
    documentRef: str
    documentTitle: str
    chunkId: str
    citationId: str
    title: str
    pageIndices: list[int]
    markdownStartLine: int | None
    markdownEndLine: int | None
    line_regions: list[AppLineRegionPayload]
    pdf_regions: list[AppPdfRegionPayload]
    snippet: str | None


class RetrievalSourceArtifact(TypedDict):
    """Artifact paired with retrieval content; consumed by chat clients."""

    toolCallId: str | None
    sources: list[RetrievalArtifactSource]


# Keep this union aligned with registered tools that return UI artifacts.
ToolArtifact = RetrievalSourceArtifact | _StatementSearchSourceArtifact


__all__ = [
    "ProjectDocumentToolResult",
    "ReadFileResult",
    "RetrievalArtifactSource",
    "RetrievalMarkdownLocation",
    "RetrievalModelResult",
    "RetrievalModelStatementContextResult",
    "RetrievalSourceArtifact",
    "RetrievalStatementMarkdownLocation",
    "ToolArtifact",
]
