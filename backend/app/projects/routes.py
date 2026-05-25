from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.core.config import get_settings
from app.documents.repository import DocumentsRepository
from app.projects.repository import ProjectsRepository
from app.documents.schemas import DocumentRead
from app.ingestion.schemas import (
    ExtractionPipelineConfig,
    ResolvedExtractionPipelineConfig,
    resolve_extraction_pipeline_config,
)
from app.projects.schemas import (
    LinkExistingDocumentsRequest,
    ProjectCreate,
    ProjectRead,
    ProjectUpdate,
)
from app.ingestion.ingest import DocumentIngestService

router = APIRouter()


def _blank_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _extraction_config_from_form(
    *,
    api_key: str | None,
    model: str | None,
    provider: str | None,
    base_url: str | None,
    chunk_limit: int | None,
) -> ExtractionPipelineConfig | None:
    normalized_api_key = _blank_to_none(api_key)
    normalized_model = _blank_to_none(model)
    normalized_provider = _blank_to_none(provider)
    normalized_base_url = _blank_to_none(base_url)
    if all(
        value is None
        for value in (
            normalized_api_key,
            normalized_model,
            normalized_provider,
            normalized_base_url,
            chunk_limit,
        )
    ):
        return None
    config_kwargs: dict[str, object] = {
        "api_key": normalized_api_key,
        "model": normalized_model,
        "base_url": normalized_base_url,
    }
    if chunk_limit is not None:
        config_kwargs["chunk_limit"] = chunk_limit
    if normalized_provider is not None:
        config_kwargs["provider"] = normalized_provider
    try:
        return ExtractionPipelineConfig(**config_kwargs)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc


def _resolve_extraction_config(
    config: ExtractionPipelineConfig | None,
) -> ResolvedExtractionPipelineConfig | None:
    try:
        return resolve_extraction_pipeline_config(config, settings=get_settings())
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc


async def _serialize_document(session: AsyncSession, document_id: UUID) -> DocumentRead:
    documents = DocumentsRepository(session)
    document = await documents.get_for_read(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    project_ids = [link.project_id for link in document.project_links]
    return DocumentRead.model_validate(document).model_copy(
        update={"project_ids": project_ids}
    )


@router.post(
    "/projects",
    response_model=ProjectRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="createProject",
)
async def create_project(
    payload: ProjectCreate,
    session: AsyncSession = Depends(get_session),
) -> ProjectRead:
    try:
        project = await ProjectsRepository(session).create(name=payload.name)
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A project with this name already exists.",
        )
    return ProjectRead.model_validate(project)


@router.get(
    "/projects",
    response_model=list[ProjectRead],
    operation_id="listProjects",
)
async def list_projects(
    name: str | None = None,
    session: AsyncSession = Depends(get_session),
) -> list[ProjectRead]:
    if name is not None:
        project = await ProjectsRepository(session).get_by_name(name)
        return [ProjectRead.model_validate(project)] if project else []
    projects = await ProjectsRepository(session).list()
    return [ProjectRead.model_validate(project) for project in projects]


@router.get(
    "/projects/{project_id}",
    response_model=ProjectRead,
    operation_id="getProject",
)
async def get_project(
    project_id: UUID, session: AsyncSession = Depends(get_session)
) -> ProjectRead:
    project = await ProjectsRepository(session).get(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Project not found."
        )
    return ProjectRead.model_validate(project)


@router.patch(
    "/projects/{project_id}",
    response_model=ProjectRead,
    operation_id="updateProject",
)
async def update_project(
    project_id: UUID,
    payload: ProjectUpdate,
    session: AsyncSession = Depends(get_session),
) -> ProjectRead:
    repository = ProjectsRepository(session)
    project = await repository.get(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Project not found."
        )
    try:
        project = await repository.update(project, name=payload.name)
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A project with this name already exists.",
        )
    return ProjectRead.model_validate(project)


@router.get(
    "/projects/{project_id}/documents",
    response_model=list[DocumentRead],
    operation_id="listProjectDocuments",
)
async def list_project_documents(
    project_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> list[DocumentRead]:
    repository = ProjectsRepository(session)
    project = await repository.get(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Project not found."
        )
    documents = await repository.list_documents(project_id)
    result: list[DocumentRead] = []
    for document in documents:
        project_ids = [link.project_id for link in document.project_links]
        result.append(
            DocumentRead.model_validate(document).model_copy(
                update={"project_ids": project_ids}
            )
        )
    return result


@router.post(
    "/projects/{project_id}/documents/upload",
    response_model=DocumentRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="uploadProjectDocument",
)
async def upload_project_document(
    project_id: UUID,
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    extraction_api_key: str | None = Form(default=None),
    extraction_model: str | None = Form(default=None),
    extraction_provider: str | None = Form(default=None),
    extraction_base_url: str | None = Form(default=None),
    extraction_chunk_limit: int | None = Form(default=None),
    session: AsyncSession = Depends(get_session),
) -> DocumentRead:
    repository = ProjectsRepository(session)
    project = await repository.get(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Project not found."
        )

    document = await DocumentIngestService(session).register_upload(
        project_id=project_id,
        upload=file,
        title=title,
        extraction_config=_resolve_extraction_config(
            _extraction_config_from_form(
                api_key=extraction_api_key,
                model=extraction_model,
                provider=extraction_provider,
                base_url=extraction_base_url,
                chunk_limit=extraction_chunk_limit,
            )
        ),
    )
    return await _serialize_document(session, document.id)


@router.post(
    "/projects/{project_id}/documents/link-existing",
    response_model=list[DocumentRead],
    operation_id="linkExistingDocuments",
)
async def link_existing_documents(
    project_id: UUID,
    payload: LinkExistingDocumentsRequest,
    session: AsyncSession = Depends(get_session),
) -> list[DocumentRead]:
    repository = ProjectsRepository(session)
    project = await repository.get(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Project not found."
        )

    try:
        documents = await DocumentIngestService(session).link_existing_documents(
            project_id=project_id,
            document_ids=payload.document_ids,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc

    serialized: list[DocumentRead] = []
    for document in documents:
        serialized.append(await _serialize_document(session, document.id))
    return serialized


@router.delete(
    "/projects/{project_id}/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="removeProjectDocument",
)
async def remove_project_document(
    project_id: UUID,
    document_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> None:
    projects = ProjectsRepository(session)
    project = await projects.get(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Project not found."
        )
    document = await DocumentsRepository(session).get_basic(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    await projects.remove_document(project_id, document_id)
    await session.commit()
