from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.common import Rect


class SelectionPageRequest(BaseModel):
    page_index: int = Field(ge=0)
    rects: list[Rect] = Field(min_length=1)


class SelectionRunRequest(BaseModel):
    document_id: UUID
    pages: list[SelectionPageRequest] = Field(min_length=1)
    text: str = Field(min_length=1)
    model: str | None = None
