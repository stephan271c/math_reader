"""Project Markdown artifact snapshots shared by HTTP and virtual-file callers."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, computed_field

from app.projects.artifact_citations import (
    ArtifactCitationProvenance,
    ProjectArtifactCitationPart,
)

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
    citation_provenance: ArtifactCitationProvenance = Field(
        default_factory=ArtifactCitationProvenance, exclude=True
    )

    @computed_field
    @property
    def citation_parts(self) -> tuple[ProjectArtifactCitationPart, ...]:
        return self.citation_provenance.public_parts()


class ProjectArtifactPageRead(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    items: list[ProjectArtifactSummaryRead]
    next_cursor: UUID | None


class ProjectArtifactUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=255)
