from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Rect(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


class DocumentScopeResponse(BaseModel):
    uses_project_documents: bool
    document_ids: list[UUID]

