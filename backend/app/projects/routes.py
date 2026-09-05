"""Project API routes for membership and project-scoped document workflows."""

from __future__ import annotations

import logging
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, status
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
from app.documents.exceptions import DocumentNotFoundError
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.repositories.documents import DocumentsRepository
from app.documents.progress import DocumentProcessingProgress
from app.documents.models import Document, statement_extraction_lease_is_active
from app.documents.schemas import (
    ProjectDocumentProcessingStatusRead,
    ProjectDocumentSearchResultRead,
    ProjectDocumentSearchPageRead,
    PROJECT_DOCUMENT_PAGE_DEFAULT,
    PROJECT_DOCUMENT_PAGE_MAX,
    ProjectDocumentStatusRead,
    ProjectDocumentStatusRequest,
    ProjectDocumentSummaryPageRead,
    ProjectDocumentSummaryRead,
    ProjectDocumentSummaryRequest,
)
from app.ingestion.ingest import DocumentIngestService
from app.ingestion.extraction_config_dispatcher import ExtractionConfigHandoffDispatcher
from app.ingestion.tex_source import stage_document_tex_source_checkpoint
from app.observability.diagnostics import require_diagnostic_recorder
from app.observability.contracts import CorrelationSnapshot
from app.projects.document_search import search_project_documents
from app.projects.exceptions import ProjectNameConflictError, ProjectNotFoundError
from app.projects.repository import (
    ProjectDocumentStatusRow,
    ProjectDocumentSummaryRow,
    ProjectsRepository,
)
from app.projects.schemas import (
    ProjectCreate,
    ProjectDocumentUploadRequest,
    ProjectRead,
    ProjectUpdate,
)

router = APIRouter()
logger = logging.getLogger(__name__)


async def _require_project(repository: ProjectsRepository, project_id: UUID):
    project = await repository.get(project_id)
    if project is None:
        raise ProjectNotFoundError()
    return project


def _compact_progress(value: object) -> DocumentProcessingProgress | None:
    if value is None:
        return None
    return DocumentProcessingProgress.model_validate(value)


def _processing_status(
    source: Document | ProjectDocumentSummaryRow | ProjectDocumentStatusRow,
) -> ProjectDocumentProcessingStatusRead:
    status = source.status
    progress = _compact_progress(source.processing_progress_json)
    phase: Literal["uploaded", "ocr", "statement_extraction", "embedding", "ready"]
    failure: Literal["failed", "interrupted"] | None = None
    completed = 0
    total: int | None = None

    if status is DocumentStatus.uploaded:
        phase = "uploaded"
    elif status in {
        DocumentStatus.ocr_pending,
        DocumentStatus.ocr_ready,
        DocumentStatus.failed,
    }:
        phase = "ocr"
        if status is DocumentStatus.ocr_ready:
            completed, total = 1, 1
        elif status is DocumentStatus.failed:
            failure = "failed"
    elif status in {
        DocumentStatus.statements_pending,
        DocumentStatus.statements_ready,
        DocumentStatus.statement_failed,
    }:
        phase = "statement_extraction"
        if status is DocumentStatus.statements_ready:
            completed, total = 1, 1
        elif status is DocumentStatus.statement_failed:
            failure = "failed"
        elif status is DocumentStatus.statements_pending and not _statement_work_active(
            source
        ):
            failure = "interrupted"
    elif status in {
        DocumentStatus.indexing_pending,
        DocumentStatus.chunks_pending,
        DocumentStatus.indexing_failed,
    }:
        phase = "embedding"
        if status is DocumentStatus.indexing_failed:
            failure = (
                "interrupted"
                if source.rag_indexing_state is RAGIndexingState.interrupted
                else "failed"
            )
        elif source.rag_indexing_state is RAGIndexingState.interrupted:
            failure = "interrupted"
    else:
        phase = "ready"
        completed, total = 1, 1

    if progress is not None and progress.phase == phase:
        completed, total = progress.completed, progress.total
    return ProjectDocumentProcessingStatusRead(
        phase=phase,
        completed=completed,
        total=total,
        failure=failure,
    )


def _statement_work_active(
    source: Document | ProjectDocumentSummaryRow | ProjectDocumentStatusRow,
) -> bool:
    if isinstance(source, Document):
        return source.statement_extraction_active
    return statement_extraction_lease_is_active(
        status=source.status,
        celery_task_id=source.statement_extraction_task_id,
        expires_at=source.statement_extraction_lease_expires_at,
    )


def _document_summary(
    source: Document | ProjectDocumentSummaryRow,
) -> ProjectDocumentSummaryRead:
    return ProjectDocumentSummaryRead(
        id=source.id,
        title=source.title,
        processing_status=_processing_status(source),
        metadata_status=source.metadata_status
        if not isinstance(source, Document)
        else None,
    )


def _document_status(source: ProjectDocumentStatusRow) -> ProjectDocumentStatusRead:
    return ProjectDocumentStatusRead(
        id=source.id,
        title=source.title,
        processing_status=_processing_status(source),
        metadata_status=source.metadata_status,
    )


@router.get(
    "/projects/{project_id}/documents/search",
    response_model=ProjectDocumentSearchPageRead,
    operation_id="searchProjectDocuments",
)
async def search_documents(
    project_id: UUID,
    q: str = Query(default="", max_length=256),
    limit: int = Query(default=30, ge=1, le=100),
    cursor: str | None = Query(default=None, max_length=2048),
    session: AsyncSession = Depends(get_session),
) -> ProjectDocumentSearchPageRead:
    await _require_project(ProjectsRepository(session), project_id)
    try:
        rows, next_cursor = await search_project_documents(
            session, project_id=project_id, query=q, limit=limit, cursor=cursor
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ProjectDocumentSearchPageRead(
        items=[
            ProjectDocumentSearchResultRead(
                **_document_summary(row).model_dump(),
                original_filename=filename,
                arxiv_id=arxiv_id,
            )
            for row, filename, arxiv_id in rows
        ],
        next_cursor=next_cursor,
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

    async with manager.quiesce_project_deletion(project_id):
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

    # SQL is already committed and the admission gate is released. Isolate
    # cleanup per namespace so one failure cannot roll back or skip later threads.
    for thread_id in thread_ids:
        try:
            await checkpoint_history.delete_thread(thread_id)
        except Exception:
            logger.warning(
                "Failed to delete LangGraph checkpoint history for chat thread %s "
                "after project %s was deleted from SQL.",
                thread_id,
                project_id,
            )


@router.get(
    "/projects/{project_id}/documents",
    response_model=ProjectDocumentSummaryPageRead,
    operation_id="listProjectDocuments",
)
async def list_project_documents(
    project_id: UUID,
    cursor: UUID | None = None,
    limit: int = Query(
        default=PROJECT_DOCUMENT_PAGE_DEFAULT,
        ge=1,
        le=PROJECT_DOCUMENT_PAGE_MAX,
    ),
    session: AsyncSession = Depends(get_session),
) -> ProjectDocumentSummaryPageRead:
    repository = ProjectsRepository(session)
    await _require_project(repository, project_id)
    documents, next_cursor = await repository.list_document_summaries(
        project_id,
        cursor=cursor,
        limit=limit,
    )
    return ProjectDocumentSummaryPageRead(
        items=[_document_summary(document) for document in documents],
        next_cursor=next_cursor,
    )


@router.delete(
    "/projects/{project_id}/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="removeProjectDocument",
)
async def remove_project_document(
    project_id: UUID,
    document_id: UUID,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> None:
    """Remove one membership and delete the document only when it becomes orphaned."""

    projects = ProjectsRepository(session)
    authority = get_chat_mutation_authority(request)
    manager = get_retained_chat_run_manager(request)
    await _require_project(projects, project_id)
    if not await projects.has_document(project_id, document_id):
        raise DocumentNotFoundError()
    await session.rollback()

    async with manager.quiesce_project(project_id):
        async with authority.local_chat_mutation():
            try:
                session.expire_all()
                projects = ProjectsRepository(session)
                await _require_project(projects, project_id)
                documents = DocumentsRepository(session)
                if await documents.lock_for_membership_removal(document_id) is None:
                    raise DocumentNotFoundError()
                if not await projects.remove_document(project_id, document_id):
                    raise DocumentNotFoundError()
                await documents.delete_orphaned_documents([document_id])
                await session.commit()
            except BaseException:
                await session.rollback()
                raise


@router.post(
    "/projects/{project_id}/documents/status",
    response_model=list[ProjectDocumentStatusRead],
    operation_id="getProjectDocumentStatuses",
)
async def get_project_document_statuses(
    project_id: UUID,
    payload: ProjectDocumentStatusRequest,
    session: AsyncSession = Depends(get_session),
) -> list[ProjectDocumentStatusRead]:
    repository = ProjectsRepository(session)
    await _require_project(repository, project_id)
    documents = await repository.get_document_statuses(
        project_id,
        payload.document_ids,
    )
    return [_document_status(document) for document in documents]


@router.post(
    "/projects/{project_id}/documents/summaries",
    response_model=list[ProjectDocumentSummaryRead],
    operation_id="getProjectDocumentSummaries",
)
async def get_project_document_summaries(
    project_id: UUID,
    payload: ProjectDocumentSummaryRequest,
    session: AsyncSession = Depends(get_session),
) -> list[ProjectDocumentSummaryRead]:
    repository = ProjectsRepository(session)
    await _require_project(repository, project_id)
    documents = await repository.get_document_summaries(
        project_id,
        payload.document_ids,
    )
    return [_document_summary(document) for document in documents]


@router.post(
    "/projects/{project_id}/documents/upload",
    response_model=ProjectDocumentSummaryRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="uploadProjectDocument",
    responses=error_response_metadata(status.HTTP_409_CONFLICT),
)
async def upload_project_document(
    project_id: UUID,
    request: Request,
    upload_request: Annotated[ProjectDocumentUploadRequest, File()],
    session: AsyncSession = Depends(get_session),
    handoff_dispatcher: ExtractionConfigHandoffDispatcher = Depends(
        get_extraction_handoff_dispatcher
    ),
) -> ProjectDocumentSummaryRead:
    """Persist a project-linked upload and auto-enqueue OCR when configured."""
    repository = ProjectsRepository(session)
    await _require_project(repository, project_id)

    extraction_config = await resolve_upload_extraction_config(
        chunk_limit=upload_request.extraction_chunk_limit,
        session=session,
        settings=request.app.state.settings,
    )
    ingest = DocumentIngestService(session)
    settings = request.app.state.settings
    try:
        document = await ingest.create_upload_record(
            project_id=project_id,
            upload=upload_request.file,
            max_size_bytes=settings.pdf_upload_max_bytes,
            ocr_auto_process_on_upload=settings.ocr_auto_process_on_upload,
        )
        document_id = document.id
        # Workers use a separate session; admission must commit before dispatch.
        await session.commit()
    except BaseException:
        await session.rollback()
        raise
    if settings.ocr_auto_process_on_upload:
        try:
            await handoff_dispatcher.dispatch_ocr(
                document_id,
                extraction_config=extraction_config,
                expected_generation_id=document.pipeline_generation_id,
                parent_request_id=get_request_id(request),
            )
        except Exception:
            # The upload remains valid if queue dispatch fails; surface the
            # failure through document state rather than rolling back the file.
            document = await ingest.record_ocr_enqueue_failure(
                document_id,
                expected_generation_id=document.pipeline_generation_id,
            )
            await session.commit()
    return _document_summary(document)


@router.post(
    "/projects/{project_id}/documents/arxiv",
    response_model=ProjectDocumentSummaryRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="importArxivProjectDocument",
    responses=error_response_metadata(
        status.HTTP_409_CONFLICT, status.HTTP_413_CONTENT_TOO_LARGE
    ),
)
async def import_arxiv_project_document(
    project_id: UUID,
    payload: ArxivDocumentImportRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
    handoff_dispatcher: ExtractionConfigHandoffDispatcher = Depends(
        get_extraction_handoff_dispatcher
    ),
) -> ProjectDocumentSummaryRead:
    """Resolve one exact arXiv version, persist it, and optionally enqueue OCR."""

    await _require_project(ProjectsRepository(session), project_id)
    extraction_config = await resolve_request_extraction_config(
        payload.extraction_config,
        session=session,
        settings=request.app.state.settings,
    )
    requested_identifier = payload.arxiv_identifier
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
        processing_checkpoint_retention_hours=(
            settings.processing_checkpoint_retention_hours
        ),
    )
    try:
        imported = await service.create_record(
            project_id=project_id,
            document_id=document_id,
            requested_identifier=requested_identifier,
            observer=acquisition_observer,
        )
        document = imported.document
        if document.id != document_id:
            raise RuntimeError("arXiv import created an unexpected document identity")
        # As with uploads, workers need committed source bytes and provenance.
        await session.commit()
    except BaseException:
        await session.rollback()
        raise
    if settings.ocr_auto_process_on_upload:
        # Keep the archive request-owned until this concrete generation reaches
        # the processing-publication boundary. The admitted pipeline can then
        # reuse it without another remote request.
        if extraction_config is not None:
            await stage_document_tex_source_checkpoint(
                session,
                document_id=document.id,
                expected_generation_id=document.pipeline_generation_id,
                source=imported.source,
                retention=service.checkpoint_retention,
            )
            await session.commit()
        try:
            await handoff_dispatcher.dispatch_ocr(
                document_id,
                extraction_config=extraction_config,
                expected_generation_id=document.pipeline_generation_id,
                parent_request_id=get_request_id(request),
            )
        except Exception:
            document = await ingest.record_ocr_enqueue_failure(
                document_id,
                expected_generation_id=document.pipeline_generation_id,
            )
            await session.commit()
    return _document_summary(document)
