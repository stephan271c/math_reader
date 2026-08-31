"""Typed payload contracts for model-visible PDF chat tools.

Tool functions serialize some shapes as JSON content and return others as UI
artifacts. Model-facing line numbers are one-indexed unless named otherwise.
"""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from app.chat.context.model_document_status import ModelDocumentStatus
from app.documents.regions import CitationLineTarget, CitationPreferredTarget
from app.external_sources.contracts import ExternalSourceEvidence
from app.statement_index.types import (
    StatementSearchSourceArtifact as _StatementSearchSourceArtifact,
)


ExternalSourceName = Literal["nlab", "stacks", "wikipedia", "arxiv"]
ExternalSourceSearchSourceName = Literal["nlab", "stacks", "wikipedia"]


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
    """Bounded document-text window with one-indexed source-line pagination."""

    document_id: str
    title: str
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


class ReadFileArtifactSource(TypedDict):
    """Exact drawable Markdown range returned by one ``read_file`` call."""

    citationId: str
    documentId: str
    title: str
    startLine: int
    endLine: int
    target: CitationLineTarget


class ReadFileSourceArtifact(TypedDict):
    """Optional exact-range navigation source paired with a file read."""

    source: ReadFileArtifactSource | None


class RetrievalMarkdownLocation(TypedDict):
    """Retrieval markdown span with one-indexed lines and zero-based offsets."""

    start_line: int | None
    end_line: int | None
    start_offset: int | None
    end_offset: int | None


class RetrievalModelStatementContextResult(TypedDict):
    """Compact statement context nested under a retrieved chunk."""

    name: str
    statement_text: str
    references: list[str]
    used_by: list[str]


class RetrievalModelCompanionResult(TypedDict):
    """Canonical missing statement part attached to a selected raw chunk."""

    statement_index: int
    name: str
    part_kind: Literal["statement", "proof"]
    text: str
    markdown_location: RetrievalMarkdownLocation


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
    companions: list[RetrievalModelCompanionResult]


class RetrievalArtifactCompanionTarget(TypedDict):
    """One independently drawable target for an attached statement part."""

    statementIndex: int
    name: str
    partKind: Literal["statement", "proof"]
    target: CitationPreferredTarget | None


class RetrievalArtifactSource(TypedDict):
    """Compact UI source payload for one retrieved chunk."""

    citationId: str
    sourceRef: str
    documentId: str
    title: str
    chunkId: str
    target: CitationPreferredTarget | None
    companions: list[RetrievalArtifactCompanionTarget]
    snippet: str | None


class RetrievalSourceArtifact(TypedDict):
    """Artifact paired with retrieval content; consumed by chat clients."""

    sources: list[RetrievalArtifactSource]


class ExternalSourceSearchModelResult(TypedDict):
    """One exact discovery passage visible to the model."""

    reference: "ExternalSourceReferenceModel"
    title: str
    chunk: str
    references: list["ExternalSourceReferenceModel"]
    source_ref: NotRequired[str]


class ExternalSourceReferenceModel(TypedDict):
    source: ExternalSourceSearchSourceName
    article: str
    offset: int


class ExternalSourceSearchModelSource(TypedDict):
    """Source-local result group; ranks are deliberately not serialized."""

    source: ExternalSourceSearchSourceName
    status: Literal["success", "no_results", "error"]
    results: list[ExternalSourceSearchModelResult]
    error_code: NotRequired[Literal["source_temporarily_unavailable"]]
    retryable: NotRequired[bool]


class ExternalSourceSearchModelContent(TypedDict):
    sources: list[ExternalSourceSearchModelSource]


class ExternalSourceFetchModelContent(TypedDict):
    source: ExternalSourceSearchSourceName
    article: str
    title: str
    content_type: Literal["external_source_markdown"]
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
    source_ref: NotRequired[str]


class ExternalSourceArtifactEntry(TypedDict):
    source: ExternalSourceName
    article_id: str
    upstream_source_key: str
    title: str
    canonical_url: str
    section_label_or_tag: str | None
    exact_model_visible_text: str
    canonical_text: str
    display_markdown: str
    result_kind: Literal["search", "fetch"]
    source_ref: NotRequired[str]
    start_offset: NotRequired[int]
    end_offset: NotRequired[int]
    canonical_source_length: NotRequired[int]
    renderer: NotRequired[Literal["official", "ar5iv"] | None]


class ExternalSourceToolArtifact(TypedDict):
    entries: list[ExternalSourceArtifactEntry]


def external_source_artifact_entry(
    evidence: ExternalSourceEvidence,
) -> ExternalSourceArtifactEntry:
    """Construct the one source-evidence entry shared by local and arXiv tools."""

    values: ExternalSourceArtifactEntry = {
        "source": evidence.source,
        "article_id": evidence.article_id,
        "upstream_source_key": evidence.upstream_source_key,
        "title": evidence.title,
        "canonical_url": evidence.canonical_url,
        "section_label_or_tag": evidence.section_label_or_tag,
        "exact_model_visible_text": evidence.exact_model_visible_text,
        "canonical_text": evidence.canonical_text,
        "display_markdown": evidence.display_markdown,
        "result_kind": evidence.result_kind,
    }
    if evidence.source == "arxiv":
        values["renderer"] = evidence.renderer
    if evidence.source_ref is not None:
        assert evidence.start_offset is not None
        assert evidence.end_offset is not None
        assert evidence.canonical_source_length is not None
        values["source_ref"] = evidence.source_ref
        values["start_offset"] = evidence.start_offset
        values["end_offset"] = evidence.end_offset
        values["canonical_source_length"] = evidence.canonical_source_length
    return values


# Keep this union aligned with registered tools that return UI artifacts.
ToolArtifact = (
    RetrievalSourceArtifact
    | ReadFileSourceArtifact
    | _StatementSearchSourceArtifact
    | ExternalSourceToolArtifact
)


__all__ = [
    "ProjectDocumentToolResult",
    "ProjectDocumentsToolResult",
    "ReadFileArtifactSource",
    "ReadFileResult",
    "ReadFileSourceArtifact",
    "ExternalSourceArtifactEntry",
    "ExternalSourceSearchSourceName",
    "ExternalSourceFetchModelContent",
    "ExternalSourceSearchModelContent",
    "ExternalSourceSearchModelResult",
    "ExternalSourceSearchModelSource",
    "ExternalSourceReferenceModel",
    "ExternalSourceName",
    "ExternalSourceToolArtifact",
    "external_source_artifact_entry",
    "CitationPreferredTarget",
    "RetrievalArtifactSource",
    "RetrievalArtifactCompanionTarget",
    "RetrievalMarkdownLocation",
    "RetrievalModelCompanionResult",
    "RetrievalModelResult",
    "RetrievalModelStatementContextResult",
    "RetrievalSourceArtifact",
    "ToolArtifact",
]
