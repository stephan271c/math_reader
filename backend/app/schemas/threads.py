from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from app.models.enums import ChatMessageRole, ChatRunStatus, ChatRunType
from app.schemas.common import DocumentScopeResponse, ORMModel, Rect


class ThreadCreate(BaseModel):
    title: str | None = Field(default=None, max_length=255)
    document_ids: list[UUID] | None = None


class ThreadDocumentUpdate(BaseModel):
    document_ids: list[UUID] = []


class ThreadRead(ORMModel):
    id: UUID
    project_id: UUID
    title: str | None
    created_at: datetime
    updated_at: datetime
    scope: DocumentScopeResponse


class ChatMessageRead(ORMModel):
    id: UUID
    thread_id: UUID
    role: ChatMessageRole
    content: str
    selection_payload: dict[str, Any] | None
    selection_context: dict[str, Any] | None
    created_at: datetime


class ChatRunRead(ORMModel):
    id: UUID
    thread_id: UUID
    user_message_id: UUID | None
    assistant_message_id: UUID | None
    run_type: ChatRunType
    status: ChatRunStatus
    checkpoint_key: str
    created_at: datetime
    updated_at: datetime


class ChatRunRequest(BaseModel):
    content: str = Field(min_length=1)
    model: str | None = None
    tool_choice: str | None = None


class SelectionRunRequest(BaseModel):
    document_id: UUID
    page_index: int = Field(ge=0)
    rects: list[Rect] = Field(min_length=1)
    text: str = Field(min_length=1)
    model: str | None = None

