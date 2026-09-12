"""Typed payload contracts for model-visible PDF chat tools.

Tool functions serialize some shapes as JSON content and return others as UI
artifacts. Source line numbers are one-indexed; read_file/discovery offsets are
zero-indexed.
"""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from app.chat.context.model_document_status import ModelDocumentStatus
from app.documents.regions import CitationLineTarget, CitationPreferredTarget
from app.external_sources.contracts import ExternalSourceEvidence
from app.statement_index.types import (
    StatementSearchSourcesArtifact as _StatementSearchSourcesArtifact,
)

ExternalSourceName = Literal["nlab", "stacks", "wikipedia", "arxiv"]
ExternalSourceSearchSourceName = Literal["nlab", "stacks", "wikipedia"]
SourceName = Literal["project", "arxiv", "nlab", "stacks", "wikipedia"]


class ProjectDocumentToolResult(TypedDict):
    """Project document summary used by the model to choose tool targets."""

    source: Literal["project"]
    reference: str
    file_path: str
    id: str
    title: str


class ProjectDocumentsToolResult(TypedDict):
    """Bounded document discovery result with no unsupported continuation."""

    documents: list[ProjectDocumentToolResult]
    truncated: bool


class ProjectDocumentArtifactResult(ProjectDocumentToolResult):
    """Internal document row retaining processing state for UI display."""

    status: ModelDocumentStatus


class ProjectDocumentsSourceArtifact(TypedDict):
    documents: list[ProjectDocumentArtifactResult]
    truncated: bool


class ReadSourceModelContent(TypedDict):
    """Minimal model-facing window shared by project and external readers."""

    source: SourceName
    title: str
    next_offset: int | None
    text: str
    source_ref: NotRequired[str]


class ReadFileArtifactSource(TypedDict):
    """Exact drawable Markdown range returned by a project file read."""

    citationId: str
    documentId: str
    title: str
    startLine: int
    endLine: int
    target: CitationLineTarget


class ReadFileSourceArtifact(TypedDict):
    """Internal read metadata and optional exact-range navigation source."""

    kind: Literal["project"]
    documentId: str
    title: str
    requestedOffset: int
    effectiveLimit: int
    totalLines: int
    startLine: int
    endLine: int
    truncatedBy: Literal["line_limit", "total_chars"] | None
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
    references: list[str]
    used_by: list[str]


class RetrievalModelAdditionalStatementPart(TypedDict):
    """Canonical missing statement part attached to a selected raw chunk."""

    name: str
    kind: Literal["statement", "proof"]
    text: str


class RetrievalModelResult(TypedDict):
    """Model-facing retrieval hit joined to artifacts by citation/source refs."""

    source: Literal["project"]
    reference: str
    file_path: str
    offset: NotRequired[int]
    document_id: str
    document_title: str
    source_ref: str
    text: str
    statements: list[RetrievalModelStatementContextResult]
    additional_statement_parts: list[RetrievalModelAdditionalStatementPart]


class RetrievalArtifactCompanionTarget(TypedDict):
    """One independently drawable target for an attached statement part."""

    statementIndex: int
    name: str
    partKind: Literal["statement", "proof"]
    markdownLocation: RetrievalMarkdownLocation
    target: CitationPreferredTarget | None


class RetrievalArtifactSource(TypedDict):
    """Compact UI source payload for one retrieved chunk."""

    citationId: str
    sourceRef: str
    documentId: str
    title: str
    chunkId: str
    rank: int
    score: float
    markdownLocation: RetrievalMarkdownLocation
    target: CitationPreferredTarget | None
    companions: list[RetrievalArtifactCompanionTarget]
    snippet: str | None


class RetrievalSourceArtifact(TypedDict):
    """Artifact paired with retrieval content; consumed by chat clients."""

    sources: list[RetrievalArtifactSource]


class ExternalSourceSearchModelResult(TypedDict):
    """One exact discovery passage visible to the model."""

    source: ExternalSourceSearchSourceName
    reference: str
    file_path: str
    offset: NotRequired[int]
    title: str
    text: str
    linked_articles: list["ExternalSourceLinkedArticleModel"]
    source_ref: NotRequired[str]


class ExternalSourceLinkedArticleModel(TypedDict):
    source: ExternalSourceSearchSourceName
    reference: str
    file_path: str
    offset: NotRequired[int]
    title: str


class ExternalSourceSearchModelSource(TypedDict):
    """Source-local result group; ranks are deliberately not serialized."""

    source: ExternalSourceSearchSourceName
    status: Literal["success", "no_results", "error"]
    results: list[ExternalSourceSearchModelResult]


class ExternalSourceSearchModelContent(TypedDict):
    sources: list[ExternalSourceSearchModelSource]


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


class ExternalReadSourceToolArtifact(ExternalSourceToolArtifact):
    kind: Literal["external"]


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
    ProjectDocumentsSourceArtifact
    | RetrievalSourceArtifact
    | ReadFileSourceArtifact
    | _StatementSearchSourcesArtifact
    | ExternalSourceToolArtifact
    | ExternalReadSourceToolArtifact
)


__all__ = [
    "ProjectDocumentToolResult",
    "ProjectDocumentArtifactResult",
    "ProjectDocumentsToolResult",
    "ProjectDocumentsSourceArtifact",
    "ReadFileArtifactSource",
    "ReadSourceModelContent",
    "ReadFileSourceArtifact",
    "ExternalSourceArtifactEntry",
    "ExternalSourceSearchSourceName",
    "ExternalReadSourceToolArtifact",
    "ExternalSourceSearchModelContent",
    "ExternalSourceSearchModelResult",
    "ExternalSourceSearchModelSource",
    "ExternalSourceLinkedArticleModel",
    "ExternalSourceName",
    "SourceName",
    "ExternalSourceToolArtifact",
    "external_source_artifact_entry",
    "CitationPreferredTarget",
    "RetrievalArtifactSource",
    "RetrievalArtifactCompanionTarget",
    "RetrievalMarkdownLocation",
    "RetrievalModelAdditionalStatementPart",
    "RetrievalModelResult",
    "RetrievalModelStatementContextResult",
    "RetrievalSourceArtifact",
    "ToolArtifact",
]
