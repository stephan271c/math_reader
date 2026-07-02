from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.core.schemas import ORMModel


class ProjectCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=255)


class ProjectUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=255)


class ProjectRead(ORMModel):
    id: UUID
    name: str


class LinkExistingDocumentsRequest(BaseModel):
    """Request to add project memberships for documents that already exist."""

    document_ids: list[UUID] = Field(min_length=1)
