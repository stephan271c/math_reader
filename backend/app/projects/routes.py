"""Project API routes for membership and project-scoped document workflows."""

from __future__ import annotations

import logging
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile, status
from pydantic import StringConstraints
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_extraction_handoff_dispatcher, get_session
from app.api.extraction_config import (
    resolve_request_extraction_config,
    resolve_upload_extraction_config,
)
from app.arxiv.observability import (
    ArxivAcquisitionDiagnosticAdapter,
)
from app.arxiv.schemas import ArxivDocumentImportRequest
from app.arxiv.service import ArxivImportService
from app.chat.agent.runtime import get_pdf_chat_checkpoint_history
from app.chat.runs.mutation import get_chat_mutation_authority
from app.chat.runs.retained import get_retained_chat_run_manager
from app.core.config import PipelineDiagnosticDetail
from app.core.error_responses import error_response_metadata
from app.core.request_id import get_request_id
from app.document_pipeline.state import indexing_progress
from app.documents.enums import DocumentStatus
from app.documents.exceptions import DocumentNotFoundError
from app.documents.repositories.documents import DocumentsRepository
from app.documents.schemas import DocumentRead
from app.documents.serialization.documents import serialize_document
from app.ingestion.ingest import DocumentIngestService
from app.ingestion.extraction_config_dispatcher import ExtractionConfigHandoffDispatcher
from app.observability.diagnostics import require_diagnostic_recorder
from app.observability.contracts import CorrelationSnapshot
from app.projects.exceptions import ProjectNameConflictError, ProjectNotFoundError
from app.projects.repository import ProjectsRepository
from app.projects.schemas import (
    LinkExistingDocumentsRequest,
    ProjectCreate,
    ProjectRead,
    ProjectUpdate,
)
from app.rag.repository import RAGCheckpointProgressReader

router = APIRouter()
logger = logging.getLogger(__name__)


async def _require_project(repository: ProjectsRepository, project_id: UUID):
    project = await repository.get(project_id)
    if project is None:
        raise ProjectNotFoundError()
    return project


async def _read_document_response(
    session: AsyncSession,
    document_id: UUID,
) -> DocumentRead:
    documents = DocumentsRepository(session)
    document = await documents.get_for_read(document_id)
    if document is None:
        raise DocumentNotFoundError()
    return serialize_document(document)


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
    except IntegrityError as exc:
        await session.rollback()
        raise ProjectNameConflictError() from exc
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
    project = await _require_project(ProjectsRepository(session), project_id)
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
    project = await _require_project(repository, project_id)
    try:
        project = await repository.update(project, name=payload.name)
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        raise ProjectNameConflictError() from exc
    return ProjectRead.model_validate(project)


@router.delete(
    "/projects/{project_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="deleteProject",
)
async def delete_project(
    project_id: UUID,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> None:
    """Delete a project, its chats, and documents no other project references."""
    projects = ProjectsRepository(session)
    authority = get_chat_mutation_authority(request)
    manager = get_retained_chat_run_manager(request)
    checkpoint_history = await get_pdf_chat_checkpoint_history(request)
    await _require_project(projects, project_id)
    await session.rollback()

    async with manager.quiesce_project(project_id):
        async with authority.local_chat_mutation():
            try:
                session.expire_all()
                projects = ProjectsRepository(session)
                project = await _require_project(projects, project_id)
                document_ids = await projects.list_project_document_ids(project_id)
                thread_ids = await projects.list_project_thread_ids(project_id)
                await projects.delete(project)
                # Documents are shared across projects, so only rows orphaned by the
                # project deletion are removed with their derived metadata.
                await DocumentsRepository(session).delete_orphaned_documents(
                    document_ids
                )
                await session.commit()
            except BaseException:
                await session.rollback()
                raise

        # SQL is already committed; isolate auxiliary cleanup per namespace so one
        # best-effort failure cannot roll back deletion or skip later threads.
        for thread_id in thread_ids:
            try:
                await checkpoint_history.delete_thread(thread_id)
            except Exception:
                logger.warning(
                    "Failed to delete LangGraph checkpoint history for chat thread %s "
                    "after project %s was deleted from SQL.",
                    thread_id,
                    project_id,
                    exc_info=True,
                )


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
    await _require_project(repository, project_id)
    documents = await repository.list_documents(project_id)
    checkpoint_progress = await RAGCheckpointProgressReader(
        session
    ).progress_by_document_ids([document.id for document in documents])
    result: list[DocumentRead] = []
    for document in documents:
        serialized = serialize_document(document)
        if document.status in {
            DocumentStatus.ocr_ready,
            DocumentStatus.indexing_pending,
            DocumentStatus.chunks_pending,
            DocumentStatus.indexing_failed,
        }:
            progress = checkpoint_progress[document.id]
            serialized = serialized.model_copy(
                update={
                    "processing_progress": indexing_progress(
                        completed=progress.completed,
                        total=progress.total,
                    )
                }
            )
        result.append(serialized)
    return result


@router.post(
    "/projects/{project_id}/documents/upload",
    response_model=DocumentRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="uploadProjectDocument",
)
async def upload_project_document(
    project_id: UUID,
    request: Request,
    title: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=255),
        Form(),
    ],
    file: UploadFile = File(...),
    extraction_api_key: str | None = Form(default=None),
    extraction_model: str | None = Form(default=None),
    extraction_provider: str | None = Form(default=None),
    extraction_base_url: str | None = Form(default=None),
    extraction_chunk_limit: int | None = Form(default=None),
    extraction_reasoning_effort: str | None = Form(default=None),
    session: AsyncSession = Depends(get_session),
    handoff_dispatcher: ExtractionConfigHandoffDispatcher = Depends(
        get_extraction_handoff_dispatcher
    ),
) -> DocumentRead:
    """Persist a project-linked upload and auto-enqueue OCR when configured."""
    repository = ProjectsRepository(session)
    await _require_project(repository, project_id)

    extraction_config = resolve_upload_extraction_config(
        api_key=extraction_api_key,
        model=extraction_model,
        provider=extraction_provider,
        base_url=extraction_base_url,
        chunk_limit=extraction_chunk_limit,
        reasoning_effort=extraction_reasoning_effort,
        settings=request.app.state.settings,
    )
    ingest = DocumentIngestService(session)
    settings = request.app.state.settings
    document = await ingest.create_upload_record(
        project_id=project_id,
        upload=file,
        title=title,
        max_size_bytes=settings.pdf_upload_max_bytes,
        ocr_auto_process_on_upload=settings.ocr_auto_process_on_upload,
    )
    document_id = document.id
    # OCR workers use a separate session, so source bytes and the project link
    # must be committed before dispatch.
    await session.commit()
    if settings.ocr_auto_process_on_upload:
        try:
            await handoff_dispatcher.dispatch_ocr(
                document_id,
                extraction_config=extraction_config,
                expected_pipeline_generation_id=document.pipeline_generation_id,
                parent_request_id=get_request_id(request),
            )
        except Exception:
            # The upload remains valid if queue dispatch fails; surface the
            # failure through document state rather than rolling back the file.
            document = await ingest.record_ocr_enqueue_failure(
                document_id,
                expected_pipeline_generation_id=document.pipeline_generation_id,
            )
            await session.commit()
    return serialize_document(document, project_ids=[project_id])


@router.post(
    "/projects/{project_id}/documents/arxiv",
    response_model=DocumentRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="importArxivProjectDocument",
    responses=error_response_metadata(status.HTTP_413_CONTENT_TOO_LARGE),
)
async def import_arxiv_project_document(
    project_id: UUID,
    payload: ArxivDocumentImportRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
    handoff_dispatcher: ExtractionConfigHandoffDispatcher = Depends(
        get_extraction_handoff_dispatcher
    ),
) -> DocumentRead:
    """Resolve one exact arXiv version, persist it, and optionally enqueue OCR."""

    await _require_project(ProjectsRepository(session), project_id)
    extraction_config = resolve_request_extraction_config(
        payload.extraction_config,
        settings=request.app.state.settings,
    )
    requested = payload.arxiv_reference
    document_id = uuid4()
    settings = request.app.state.settings
    acquisition_observer = None
    if settings.pipeline_diagnostic_detail is not PipelineDiagnosticDetail.OFF:
        acquisition_observer = ArxivAcquisitionDiagnosticAdapter(
            require_diagnostic_recorder(request),
            correlation=CorrelationSnapshot(
                request_id=get_request_id(request),
                document_id=document_id,
                project_id=project_id,
            ),
        )
    ingest = DocumentIngestService(session)
    service = ArxivImportService(
        session,
        request.app.state.arxiv_client,
        ingest,
        pdf_upload_max_bytes=settings.pdf_upload_max_bytes,
        ocr_auto_process_on_upload=settings.ocr_auto_process_on_upload,
    )
    document = await service.create_record(
        project_id=project_id,
        document_id=document_id,
        requested=requested,
        requested_title=payload.title,
        observer=acquisition_observer,
    )
    if document.id != document_id:
        raise RuntimeError("arXiv import created an unexpected document identity")
    # As with uploads, workers need committed source bytes and provenance.
    await session.commit()
    if settings.ocr_auto_process_on_upload:
        try:
            await handoff_dispatcher.dispatch_ocr(
                document_id,
                extraction_config=extraction_config,
                expected_pipeline_generation_id=document.pipeline_generation_id,
                parent_request_id=get_request_id(request),
            )
        except Exception:
            document = await ingest.record_ocr_enqueue_failure(
                document_id,
                expected_pipeline_generation_id=document.pipeline_generation_id,
            )
            await session.commit()
    return serialize_document(document, project_ids=[project_id])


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
    """Attach existing documents without transferring document ownership."""
    repository = ProjectsRepository(session)
    await _require_project(repository, project_id)

    documents = await DocumentIngestService(session).link_existing_documents(
        project_id=project_id,
        document_ids=payload.document_ids,
    )
    await session.commit()

    serialized: list[DocumentRead] = []
    for document in documents:
        serialized.append(await _read_document_response(session, document.id))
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
    """Remove a project membership link while leaving the document record intact."""
    projects = ProjectsRepository(session)
    await _require_project(projects, project_id)
    document = await DocumentsRepository(session).get_basic(document_id)
    if document is None:
        raise DocumentNotFoundError()
    await projects.remove_document(project_id, document_id)
    await session.commit()
