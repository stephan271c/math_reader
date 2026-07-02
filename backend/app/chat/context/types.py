"""Core chat context types shared by request handling, metadata, and rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from app.chat.context.project_document_context_types import ProjectDocumentsContext
from app.chat.context.selection_types import SelectionInput
from app.projects.snapshots import (
    ProjectDocumentSnapshot,
    ProjectDocumentSnapshotMetadata,
)


class CurrentPdfPageContext(TypedDict):
    """Zero-based PDF page identity plus optional one-indexed markdown window."""

    document_id: str
    page_index: int
    page_number: int
    markdown_start_line: NotRequired[int | None]
    markdown_end_line: NotRequired[int | None]
    mapping_method: NotRequired[str | None]
    confidence: NotRequired[str | None]


class PdfChatContextBaselineMetadata(TypedDict):
    schemaVersion: Literal[1]
    projectDocuments: ProjectDocumentsContext
    projectDocumentSnapshots: list[ProjectDocumentSnapshotMetadata]
    initialCurrentPdfName: str | None
    initialCurrentPdfDocumentId: str | None
    initialCurrentPdfPage: CurrentPdfPageContext | None


@dataclass(frozen=True, slots=True)
class PdfChatContextBaseline:
    """Persisted baseline used to detect context changes across chat turns."""

    schema_version: Literal[1]
    project_documents: ProjectDocumentsContext
    project_document_snapshots: tuple[ProjectDocumentSnapshot, ...]
    initial_current_pdf_name: str | None
    initial_current_pdf_document_id: str | None
    initial_current_pdf_page: CurrentPdfPageContext | None

    def to_metadata(self) -> PdfChatContextBaselineMetadata:
        return {
            "schemaVersion": self.schema_version,
            "projectDocuments": self.project_documents,
            "projectDocumentSnapshots": [
                snapshot.to_metadata() for snapshot in self.project_document_snapshots
            ],
            "initialCurrentPdfName": self.initial_current_pdf_name,
            "initialCurrentPdfDocumentId": self.initial_current_pdf_document_id,
            "initialCurrentPdfPage": self.initial_current_pdf_page,
        }


class PdfChatContext(TypedDict):
    project_id: str
    selection: SelectionInput | None
    currentPdfName: str | None
    currentPdfDocumentId: str | None
    currentPdfPage: CurrentPdfPageContext | None
    contextBaseline: PdfChatContextBaselineMetadata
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
