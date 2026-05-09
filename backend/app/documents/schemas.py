from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import Field

from app.documents.enums import DocumentStatus
from app.shared.schemas import ORMModel


class DocumentRead(ORMModel):
    id: UUID
    title: str
    original_filename: str
    content_type: str | None
    file_size: int
    checksum_sha256: str
    status: DocumentStatus
    created_at: datetime
    updated_at: datetime
    project_ids: list[UUID] = Field(default_factory=list)
