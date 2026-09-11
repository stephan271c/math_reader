"""Project Markdown artifact snapshots shared by HTTP and virtual-file callers."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

PROJECT_ARTIFACT_PAGE_DEFAULT = 100
PROJECT_ARTIFACT_PAGE_MAX = 200


class ProjectArtifactSummaryRead(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="forbid", frozen=True)

    id: UUID
    project_id: UUID
    filename: str
    title: str
    created_at: datetime
    updated_at: datetime


class ProjectArtifactRead(ProjectArtifactSummaryRead):
    content: str


class ProjectArtifactPageRead(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    items: list[ProjectArtifactSummaryRead]
    next_cursor: UUID | None
