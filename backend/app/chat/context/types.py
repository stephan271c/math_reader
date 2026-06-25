from __future__ import annotations

from typing import NotRequired, TypedDict

from app.chat.context.project_document_context_types import ProjectDocumentsContext
from app.chat.context.selection_types import SelectionInput
from app.projects.snapshots import ProjectDocumentSnapshotMetadata


class CurrentPdfPageContext(TypedDict):
    document_id: str
    page_index: int
    page_number: int
    markdown_start_line: NotRequired[int | None]
    markdown_end_line: NotRequired[int | None]
    mapping_method: NotRequired[str | None]
    confidence: NotRequired[str | None]


class PdfChatContextBaseline(TypedDict):
    projectDocuments: ProjectDocumentsContext
    projectDocumentSnapshots: list[ProjectDocumentSnapshotMetadata]
    initialCurrentPdfName: str | None
    initialCurrentPdfDocumentId: str | None
    initialCurrentPdfPage: CurrentPdfPageContext | None


class PdfChatContext(TypedDict):
    project_id: str
    selection: SelectionInput | None
    currentPdfName: str | None
    currentPdfDocumentId: str | None
    currentPdfPage: CurrentPdfPageContext | None
    contextBaseline: PdfChatContextBaseline
    agentModel: str | None
    agentApiKey: str | None
    agentProvider: str | None
    agentBaseUrl: str | None
    agentReasoningEffort: str | None


class PdfChatObservabilityContext(TypedDict):
    observabilityRequestId: str
    observabilityThreadId: str
    observabilityChatMessageId: str
    observabilityChatTurnId: str


class PdfChatModelCallContext(PdfChatContext, PdfChatObservabilityContext):
    pass
