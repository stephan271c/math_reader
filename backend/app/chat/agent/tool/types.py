from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from app.chat.context.model_document_status import ModelDocumentStatus
from app.documents.regions import AppLineRegionPayload, AppPdfRegionPayload
from app.statement_index.types import (
    StatementSearchSourceArtifact as _StatementSearchSourceArtifact,
)


class ProjectDocumentToolResult(TypedDict):
    id: str
    title: str
    status: ModelDocumentStatus


class ReadFileResult(TypedDict):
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
    start_line: int | None
    end_line: int | None
    start_offset: int | None
    end_offset: int | None


class RetrievalStatementMarkdownLocation(TypedDict):
    start_line: int | None
    end_line: int | None
    start_offset: NotRequired[int | None]
    end_offset: NotRequired[int | None]


class RetrievalModelStatementContextResult(TypedDict):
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
    toolCallId: str | None
    sources: list[RetrievalArtifactSource]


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
