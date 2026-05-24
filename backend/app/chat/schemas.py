from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.chat.agent.types import SelectionInput
from app.chat.enums import ChatMessageRole
from app.core.schemas import ORMModel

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


class ChatRunRequest(BaseModel):
    message: str
    message_id: UUID | None = None
    selection: SelectionInput | None = None
    currentPdfName: str | None = None
    currentPdfDocumentId: str | None = None
    currentPdfPage: CurrentPdfPageInput | None = None
    agentModel: str | None = None
    agentApiKey: str | None = None
    agentProvider: str | None = None
    agentBaseUrl: str | None = None
    agentReasoningEffort: str | None = None


class ChatRerunRequest(BaseModel):
    selection: SelectionInput | None = None
    currentPdfName: str | None = None
    currentPdfDocumentId: str | None = None
    currentPdfPage: CurrentPdfPageInput | None = None
    agentModel: str | None = None
    agentApiKey: str | None = None
    agentProvider: str | None = None
    agentBaseUrl: str | None = None
    agentReasoningEffort: str | None = None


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
