from __future__ import annotations

from uuid import UUID

from fastapi import UploadFile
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


class ProjectDocumentUploadRequest(BaseModel):
    """Closed multipart contract for one source PDF and optional overrides."""

    model_config = ConfigDict(extra="forbid")

    file: UploadFile
    extraction_api_key: str | None = None
    extraction_model: str | None = None
    extraction_provider: str | None = None
    extraction_base_url: str | None = None
    extraction_chunk_limit: int | None = None
    extraction_reasoning_effort: str | None = None
