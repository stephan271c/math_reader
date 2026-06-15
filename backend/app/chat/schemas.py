from __future__ import annotations

from datetime import datetime
from math import isfinite
from typing import Annotated, Any, Literal, cast
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator

from app.chat.enums import ChatMessageRole
from app.chat.context.selection_types import (
    SelectionExpansionInput,
    SelectionInput,
    SelectionStatementInput,
)
from app.core.schemas import ORMModel
from app.selection_debug_metrics import (
    SelectionDebugMetrics,
    sanitize_selection_debug_metrics,
)

ThreadTitle = Annotated[str, Field(min_length=1, max_length=255)]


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


class ChatThreadRead(ORMModel):
    id: UUID
    project_id: UUID
    title: str
    preview: str | None = None
    created_at: datetime
    updated_at: datetime


class ChatMessageRead(ORMModel):
    id: UUID
    thread_id: UUID
    role: ChatMessageRole
    content: str
    metadata_json: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime


class CurrentPdfPageInput(BaseModel):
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


class ActiveSelectionRectRequest(BaseModel):
    x0: float = Field(strict=True)
    y0: float = Field(strict=True)
    x1: float = Field(strict=True)
    y1: float = Field(strict=True)

    @model_validator(mode="after")
    def normalize_and_validate_area(self) -> ActiveSelectionRectRequest:
        if not all(isfinite(value) for value in (self.x0, self.y0, self.x1, self.y1)):
            raise ValueError("selection coordinates must be finite")

        x0, x1 = sorted((self.x0, self.x1))
        y0, y1 = sorted((self.y0, self.y1))
        if x1 <= x0 or y1 <= y0:
            raise ValueError("selection rectangle must have positive area")

        self.x0 = x0
        self.y0 = y0
        self.x1 = x1
        self.y1 = y1
        return self


class ActiveSelectionPageRequest(BaseModel):
    page_index: int = Field(strict=True, ge=0)
    rects: list[ActiveSelectionRectRequest] = Field(min_length=1)


class ActiveSelectionRequest(BaseModel):
    document_id: str = Field(min_length=1)
    document_title: str | None = None
    pages: list[ActiveSelectionPageRequest] = Field(min_length=1)
    text: str = Field(min_length=1)
    raw_pdf_text: str | None = None
    statements: list[SelectionStatementInput] | None = None
    selection_expansion: SelectionExpansionInput | None = None
    debug_metrics: SelectionDebugMetrics | None = None

    @field_validator("document_id", "text")
    @classmethod
    def reject_blank_required_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("selection text fields must not be blank")
        return value

    def to_selection_input(self) -> SelectionInput:
        return cast(SelectionInput, self.model_dump(exclude_none=True))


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
