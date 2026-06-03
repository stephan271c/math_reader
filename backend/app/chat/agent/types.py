from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, NotRequired, Required, TypedDict

from langchain_core.messages import BaseMessage

from app.chat.agent.model_document_status import ModelDocumentStatus
from app.selection_debug_metrics import SelectionDebugMetrics


class RectInput(TypedDict):
    x0: float
    y0: float
    x1: float
    y1: float


class SelectionPageInput(TypedDict):
    page_index: int
    rects: list[RectInput]


class PdfRegion(TypedDict):
    page_index: int
    bbox_2d: list[float]


class LineRegion(TypedDict, total=False):
    page_index: Required[int]
    bbox_2d: list[float] | None
    global_line_index: int
    block_index: int
    line_index: int


class SelectionInput(TypedDict):
    document_id: str
    document_title: NotRequired[str | None]
    pages: list[SelectionPageInput]
    text: str
    raw_pdf_text: NotRequired[str | None]
    statements: NotRequired[list[dict[str, Any]]]
    selection_expansion: NotRequired[dict[str, Any] | None]
    debug_metrics: NotRequired[SelectionDebugMetrics | None]


@dataclass(slots=True)
class DocumentSummary:
    id: str
    title: str
    status: ModelDocumentStatus


class ProjectDocumentContextItem(TypedDict):
    id: str
    title: str
    status: ModelDocumentStatus
    is_current: bool


class ProjectDocumentSnapshotContext(TypedDict):
    id: str
    title: str
    status: str
    checksum_sha256: str | None
    source_pdf_sha256: str | None
    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None


class ProjectDocumentContextEvent(TypedDict):
    item: ProjectDocumentContextItem
    snapshot: ProjectDocumentSnapshotContext


class MentionedStatementContext(TypedDict):
    document_id: str
    document_title: str
    statement_index: int
    name: str
    reference_names: list[str]
    used_by_names: list[str]
    markdown_start_line: int | None
    markdown_end_line: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None


class ProjectDocumentsContext(TypedDict):
    total_count: int
    rendered_count: int
    truncated: bool
    items: list[ProjectDocumentContextItem]


class CurrentPdfPageContext(TypedDict):
    document_id: str
    page_index: int
    page_number: int
    markdown_start_line: NotRequired[int | None]
    markdown_end_line: NotRequired[int | None]
    mapping_method: NotRequired[str | None]
    confidence: NotRequired[str | None]


class PdfChatContextBaseline(TypedDict, total=False):
    projectDocuments: ProjectDocumentsContext
    projectDocumentSnapshots: list[ProjectDocumentSnapshotContext]
    initialCurrentPdfName: str | None
    initialCurrentPdfDocumentId: str | None
    initialCurrentPdfPage: CurrentPdfPageContext | None


class PdfChatContext(TypedDict):
    project_id: str
    selection: SelectionInput | None
    currentPdfName: NotRequired[str | None]
    currentPdfDocumentId: NotRequired[str | None]
    currentPdfPage: NotRequired[CurrentPdfPageContext | None]
    projectDocuments: NotRequired[ProjectDocumentsContext]
    contextBaseline: NotRequired[PdfChatContextBaseline]
    agentModel: str | None
    agentApiKey: str | None
    agentProvider: NotRequired[str | None]
    agentBaseUrl: str | None
    agentReasoningEffort: NotRequired[str | None]


class PdfTurnAgentInput(TypedDict):
    messages: list[BaseMessage]


class ProjectDocumentToolResult(TypedDict):
    id: str
    title: str
    status: ModelDocumentStatus


class StatementContextResult(TypedDict):
    document_id: str
    document_title: str | None
    statement_index: int
    name: str
    statement_type: str | None
    author_label: str | None
    system_number: str | None
    labels: list[dict[str, str]]
    aliases: list[str]
    references: NotRequired[list[int]]
    used_by: NotRequired[list[int]]
    reference_names: NotRequired[list[str]]
    used_by_names: NotRequired[list[str]]
    statement: str
    proof: str | None
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    page_indices: list[int]
    pdf_regions: list[PdfRegion]
    line_regions: list[LineRegion]
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None
    proof_page_indices: list[int]
    proof_pdf_regions: list[PdfRegion]
    proof_line_regions: list[LineRegion]
    snippet: str | None
    matched_parts: NotRequired[list[str]]
    coverage: NotRequired[float]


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
    chunk_id: str
    citation_id: str
    score: float
    text: str
    markdown_location: RetrievalMarkdownLocation
    statements: list[RetrievalModelStatementContextResult]


class RetrievalArtifactSource(TypedDict):
    sourceId: str
    documentId: str
    documentTitle: str
    chunkId: str
    citationId: str
    title: str
    pageIndices: list[int]
    markdownStartLine: int | None
    markdownEndLine: int | None
    line_regions: list[LineRegion]
    pdf_regions: list[PdfRegion]
    snippet: str | None


class RetrievalSourceArtifact(TypedDict):
    toolCallId: str | None
    sources: list[RetrievalArtifactSource]


class StatementSearchSourceTarget(TypedDict):
    kind: str
    label: str
    page_indices: list[int]
    line_regions: list[LineRegion]
    pdf_regions: list[PdfRegion]


class StatementSearchSourceArtifact(TypedDict):
    toolCallId: str | None
    document_id: str
    document_title: str
    statement_index: int
    name: str
    targets: list[StatementSearchSourceTarget]


ToolArtifact = RetrievalSourceArtifact | StatementSearchSourceArtifact


class StatementRelationshipResult(TypedDict):
    document_id: str
    statement_index: int
    citation_id: str
    name: str
    statement_type: str | None
    author_label: str | None
    system_number: str | None


class StatementMarkdownLocation(TypedDict):
    start_line: int | None
    end_line: int | None
    start_offset: int | None
    end_offset: int | None


class StatementSearchResult(TypedDict):
    document_id: str
    document_title: str
    name: str
    statement: str
    proof: str | None
    markdown_location: StatementMarkdownLocation
    proof_markdown_location: StatementMarkdownLocation
    equations: list[Any]
    references: list[str]
    used_by: list[str]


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


class PersistedStepStartPart(TypedDict):
    type: Literal["step-start"]


class PersistedToolPart(TypedDict):
    type: str
    toolCallId: str
    state: Literal["input-available", "output-available", "output-error"]
    input: dict[str, Any]
    title: str
    output: NotRequired[Any]
    errorText: NotRequired[str]


class PersistedDataPart(TypedDict):
    type: str
    id: NotRequired[str]
    data: Any


type PersistedUiPart = PersistedStepStartPart | PersistedToolPart | PersistedDataPart


class ChatMessageMetadata(TypedDict, total=False):
    selection: SelectionInput | None
    ui_parts: list[PersistedUiPart]
    empty_response: bool
    citation_context: dict[str, str | None]
    reading_position: dict[str, Any]
    current_pdf_page: CurrentPdfPageContext | None
    project_document: ProjectDocumentContextItem
    project_document_snapshot: ProjectDocumentSnapshotContext
    mentioned_statements: list[MentionedStatementContext]
