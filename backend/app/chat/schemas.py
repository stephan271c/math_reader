from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.chat.graph.types import SelectionInput
from app.chat.enums import ChatMessageRole
from app.shared.schemas import ORMModel


class ChatThreadCreate(BaseModel):
    title: str | None = None
    document_ids: list[UUID] = Field(default_factory=list)


class ChatThreadUpdate(BaseModel):
    title: str | None = None
    document_ids: list[UUID] | None = None


class ChatThreadRead(ORMModel):
    id: UUID
    project_id: UUID
    title: str | None
    document_ids: list[UUID]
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


class ChatRunRequest(BaseModel):
    message: str
    message_id: UUID | None = None
    document_ids: list[UUID] | None = None
    selection: SelectionInput | None = None
    currentPdfName: str | None = None
    currentPdfDocumentId: str | None = None
    agentModel: str | None = None
    agentApiKey: str | None = None
    agentProvider: str | None = None
    agentBaseUrl: str | None = None
    agentReasoningEffort: str | None = None


class ChatRerunRequest(BaseModel):
    document_ids: list[UUID] | None = None
    selection: SelectionInput | None = None
    currentPdfName: str | None = None
    currentPdfDocumentId: str | None = None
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
