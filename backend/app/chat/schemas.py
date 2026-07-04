"""Request and response schemas for the chat HTTP boundary.

These models preserve the client payload shape while projecting selection data
into app-owned context contracts used by chat runs.
"""

from __future__ import annotations

from datetime import datetime
import math
from typing import Annotated, Any, Literal, cast
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.chat.enums import ChatMessageRole
from app.chat.context.selection_types import (
    SelectionExpansionInput,
    SelectionInput,
    SelectionStatementInput,
)
from app.core.schemas import ORMModel
from app.documents.schemas import SelectionOffsetRange
from app.selection.geometry import StrictSelectionRect
from app.selection.sentence_indices import SentenceIndex
from app.selection.debug_metrics import (
    SelectionDebugMetrics,
    sanitize_selection_debug_metrics,
)

ThreadTitle = Annotated[str, Field(min_length=1, max_length=255)]
StrictString = Annotated[str, Field(strict=True)]
PositivePageNumber = Annotated[int, Field(strict=True, ge=1)]


class ChatThreadCreate(BaseModel):
    title: ThreadTitle

    @field_validator("title", mode="before")
    @classmethod
    def normalize_title(cls, value: object) -> object:
        if isinstance(value, str):
            return " ".join(value.strip().split())
        return value


class ChatThreadUpdate(BaseModel):
    title: ThreadTitle

    @field_validator("title", mode="before")
    @classmethod
    def normalize_title(cls, value: object) -> object:
        if isinstance(value, str):
            return " ".join(value.strip().split())
        return value


class _ChatThreadWorkspaceStateCore(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    open_document_ids: list[UUID] = Field(alias="openDocumentIds")
    active_document_id: UUID | None = Field(alias="activeDocumentId")
    page_by_document_id: dict[UUID, PositivePageNumber] = Field(
        alias="pageByDocumentId"
    )

    @model_validator(mode="after")
    def validate_workspace_references(self):
        open_document_ids = self.open_document_ids
        open_document_id_set = set(open_document_ids)
        if len(open_document_id_set) != len(open_document_ids):
            raise ValueError("openDocumentIds must not contain duplicates")
        if (
            self.active_document_id is not None
            and self.active_document_id not in open_document_id_set
        ):
            raise ValueError("activeDocumentId must be one of openDocumentIds")
        unopened_page_document_ids = [
            document_id
            for document_id in self.page_by_document_id
            if document_id not in open_document_id_set
        ]
        if unopened_page_document_ids:
            raise ValueError("pageByDocumentId keys must be in openDocumentIds")
        return self


class ChatThreadWorkspaceStateUpdate(_ChatThreadWorkspaceStateCore):
    pass


class ChatThreadWorkspaceStateRead(_ChatThreadWorkspaceStateCore):
    schema_version: Literal[1] = Field(alias="schemaVersion")


class ChatThreadRead(ORMModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: UUID
    project_id: UUID
    title: str
    preview: str | None = None
    workspace_state: ChatThreadWorkspaceStateRead = Field(alias="workspaceState")
    created_at: datetime
    updated_at: datetime


class ChatMessageRead(ORMModel):
    """Public message shape; generated context rows are filtered by routes."""

    id: UUID
    thread_id: UUID
    role: ChatMessageRole
    content: str
    # Chat metadata is intentionally extensible persisted JSON. Known keys are
    # validated at the runtime decoding boundary in app.chat.context before use.
    metadata_json: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime


class CurrentPdfPageInput(BaseModel):
    """Client-reported reading position using zero-based index and one-based label."""

    document_id: UUID
    page_index: int = Field(ge=0)
    page_number: int = Field(ge=1)


def _selection_with_sanitized_debug_metrics(value: object) -> object:
    if not isinstance(value, dict):
        return value
    clean = dict(value)
    if "debug_metrics" in clean:
        metrics = sanitize_selection_debug_metrics(clean.get("debug_metrics"))
        if metrics is None:
            clean.pop("debug_metrics", None)
        else:
            clean["debug_metrics"] = metrics
    return clean


class ActiveSelectionRectRequest(StrictSelectionRect):
    pass


class ActiveSelectionPageRequest(BaseModel):
    """Selection rectangles grouped by zero-based PDF page index."""

    page_index: int = Field(strict=True, ge=0)
    rects: list[ActiveSelectionRectRequest] = Field(min_length=1)


class ActiveSelectionExpansionRequest(BaseModel):
    """Statement-expansion metadata attached to a user text selection."""

    model_config = ConfigDict(extra="forbid")

    original_offsets: SelectionOffsetRange
    expanded_offsets: SelectionOffsetRange
    threshold: float = Field(allow_inf_nan=False)
    expanded_statement_indices: list[SentenceIndex]
    expanded_statement_names: list[StrictString] = Field(default_factory=list)

    @field_validator("threshold", mode="before")
    @classmethod
    def reject_invalid_threshold(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError("selection expansion threshold must be a finite number")
        if not math.isfinite(float(value)):
            raise ValueError("selection expansion threshold must be finite")
        return value

    def to_selection_expansion_input(self) -> SelectionExpansionInput:
        """Project request validation into the persisted selection context shape."""

        expansion: dict[str, object] = {
            "original_offsets": self.original_offsets.model_dump(mode="json"),
            "expanded_offsets": self.expanded_offsets.model_dump(mode="json"),
            "threshold": self.threshold,
            "expanded_statement_indices": list(self.expanded_statement_indices),
        }
        if "expanded_statement_names" in self.model_fields_set:
            expansion["expanded_statement_names"] = list(self.expanded_statement_names)
        return cast(SelectionExpansionInput, expansion)


class ActiveSelectionRequest(BaseModel):
    """Client selection payload carried into chat context generation."""

    document_id: str = Field(min_length=1)
    document_title: str | None = None
    pages: list[ActiveSelectionPageRequest] = Field(min_length=1)
    text: str = Field(min_length=1)
    raw_pdf_text: str | None = None
    source_offsets: SelectionOffsetRange | None = None
    sentence_indices: list[SentenceIndex] | None = None
    statements: list[SelectionStatementInput] | None = None
    selection_expansion: ActiveSelectionExpansionRequest | None = None
    debug_metrics: SelectionDebugMetrics | None = None

    @field_validator("document_id", "text")
    @classmethod
    def reject_blank_required_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("selection text fields must not be blank")
        return value

    def to_selection_input(self) -> SelectionInput:
        """Return the app-owned selection context shape consumed by chat runs."""

        selection = self.model_dump(exclude_none=True)
        if self.selection_expansion is not None:
            selection["selection_expansion"] = (
                self.selection_expansion.to_selection_expansion_input()
            )
        return cast(SelectionInput, selection)


class ChatRunRequest(BaseModel):
    message: str
    message_id: UUID | None = None
    selection: ActiveSelectionRequest | None = None
    currentPdfName: str | None = None
    currentPdfDocumentId: str | None = None
    currentPdfPage: CurrentPdfPageInput | None = None
    agentModel: str | None = None
    agentApiKey: str | None = None
    agentProvider: str | None = None
    agentBaseUrl: str | None = None
    agentReasoningEffort: str | None = None

    @field_validator("selection", mode="before")
    @classmethod
    def sanitize_selection_debug_metrics(cls, value: object) -> object:
        return _selection_with_sanitized_debug_metrics(value)


class ChatRerunRequest(BaseModel):
    selection: ActiveSelectionRequest | None = None
    currentPdfName: str | None = None
    currentPdfDocumentId: str | None = None
    currentPdfPage: CurrentPdfPageInput | None = None
    agentModel: str | None = None
    agentApiKey: str | None = None
    agentProvider: str | None = None
    agentBaseUrl: str | None = None
    agentReasoningEffort: str | None = None

    @field_validator("selection", mode="before")
    @classmethod
    def sanitize_selection_debug_metrics(cls, value: object) -> object:
        return _selection_with_sanitized_debug_metrics(value)


class ChatEditRequest(ChatRunRequest):
    pass


class ChatSseEvent(BaseModel):
    """Legacy chat SSE envelope; active streams emit UI message chunks."""

    event: Literal[
        "message_start",
        "step_start",
        "step_end",
        "text_delta",
        "message_end",
        "error",
        "done",
    ]
    data: dict[str, Any] = Field(default_factory=dict)
