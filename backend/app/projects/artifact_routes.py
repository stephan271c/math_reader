"""Read-only project Markdown endpoints for document-panel navigation."""

from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request

from app.projects.artifact_schemas import (
    PROJECT_ARTIFACT_PAGE_DEFAULT,
    PROJECT_ARTIFACT_PAGE_MAX,
    ProjectArtifactPageRead,
    ProjectArtifactRead,
)
from app.projects.artifacts import ProjectArtifactService

router = APIRouter()


def get_project_artifact_service(request: Request) -> ProjectArtifactService:
    return ProjectArtifactService(request.app.state.session_factory)


@router.get(
    "/projects/{project_id}/artifacts",
    response_model=ProjectArtifactPageRead,
    operation_id="listProjectArtifacts",
)
async def list_project_artifacts(
    project_id: UUID,
    cursor: UUID | None = None,
    limit: int = Query(
        default=PROJECT_ARTIFACT_PAGE_DEFAULT, ge=1, le=PROJECT_ARTIFACT_PAGE_MAX
    ),
    service: ProjectArtifactService = Depends(get_project_artifact_service),
) -> ProjectArtifactPageRead:
    return await service.list(project_id, cursor=cursor, limit=limit)


@router.get(
    "/projects/{project_id}/artifacts/{artifact_id}",
    response_model=ProjectArtifactRead,
    operation_id="getProjectArtifact",
)
async def read_project_artifact(
    project_id: UUID,
    artifact_id: UUID,
    service: ProjectArtifactService = Depends(get_project_artifact_service),
) -> ProjectArtifactRead:
    return await service.read(project_id, artifact_id)
