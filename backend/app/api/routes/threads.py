from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.models.chat import ChatThread
from app.models.enums import ChatRunType, DocumentStatus
from app.repositories.projects import ProjectsRepository
from app.repositories.threads import ThreadsRepository
from app.schemas.common import DocumentScopeResponse
from app.schemas.threads import ChatMessageRead, ChatRunRequest, SelectionRunRequest, ThreadCreate, ThreadDocumentUpdate, ThreadRead
from app.services.agent_runner import StubAgentRunner
from app.services.selection_resolution import SelectionResolutionService

router = APIRouter()


async def _ensure_project(session: AsyncSession, project_id: UUID):
    project = await ProjectsRepository(session).get(project_id)
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    return project


async def _ensure_thread(session: AsyncSession, thread_id: UUID) -> ChatThread:
    thread = await ThreadsRepository(session).get_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found.")
    return thread


async def _validate_document_scope(
    session: AsyncSession,
    *,
    project_id: UUID,
    document_ids: Sequence[UUID],
) -> None:
    project_documents = await ProjectsRepository(session).list_documents(project_id)
    available_ids = {document.id for document in project_documents}
    invalid = [str(document_id) for document_id in document_ids if document_id not in available_ids]
    if invalid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Documents are not linked to the project: {', '.join(invalid)}",
        )


async def _serialize_thread(session: AsyncSession, thread: ChatThread) -> ThreadRead:
    repository = ThreadsRepository(session)
    pinned_document_ids = [link.document_id for link in thread.document_links]
    effective_document_ids = await repository.get_effective_documents(thread)
    scope = DocumentScopeResponse(
        uses_project_documents=not bool(pinned_document_ids),
        document_ids=effective_document_ids,
    )
    return ThreadRead(
        id=thread.id,
        project_id=thread.project_id,
        title=thread.title,
        created_at=thread.created_at,
        updated_at=thread.updated_at,
        scope=scope,
    )


@router.post("/projects/{project_id}/threads", response_model=ThreadRead, status_code=status.HTTP_201_CREATED)
async def create_thread(
    project_id: UUID,
    payload: ThreadCreate,
    session: AsyncSession = Depends(get_session),
) -> ThreadRead:
    await _ensure_project(session, project_id)
    repository = ThreadsRepository(session)
    thread = await repository.create_thread(project_id=project_id, title=payload.title)
    if payload.document_ids:
        await _validate_document_scope(session, project_id=project_id, document_ids=payload.document_ids)
        await repository.replace_thread_documents(thread.id, payload.document_ids)
    await session.commit()
    thread = await repository.get_thread(thread.id)
    assert thread is not None
    return await _serialize_thread(session, thread)


@router.get("/projects/{project_id}/threads", response_model=list[ThreadRead])
async def list_project_threads(
    project_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> list[ThreadRead]:
    await _ensure_project(session, project_id)
    threads = await ThreadsRepository(session).list_project_threads(project_id)
    return [await _serialize_thread(session, thread) for thread in threads]


@router.get("/threads/{thread_id}", response_model=ThreadRead)
async def get_thread(thread_id: UUID, session: AsyncSession = Depends(get_session)) -> ThreadRead:
    thread = await _ensure_thread(session, thread_id)
    return await _serialize_thread(session, thread)


@router.get("/threads/{thread_id}/messages", response_model=list[ChatMessageRead])
async def list_thread_messages(
    thread_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> list[ChatMessageRead]:
    await _ensure_thread(session, thread_id)
    messages = await ThreadsRepository(session).list_messages(thread_id)
    return [ChatMessageRead.model_validate(message) for message in messages]


@router.put("/threads/{thread_id}/documents", response_model=ThreadRead)
async def replace_thread_documents(
    thread_id: UUID,
    payload: ThreadDocumentUpdate,
    session: AsyncSession = Depends(get_session),
) -> ThreadRead:
    repository = ThreadsRepository(session)
    thread = await _ensure_thread(session, thread_id)
    if payload.document_ids:
        await _validate_document_scope(session, project_id=thread.project_id, document_ids=payload.document_ids)
    await repository.replace_thread_documents(thread_id, payload.document_ids)
    await session.commit()
    thread = await repository.get_thread(thread_id)
    assert thread is not None
    return await _serialize_thread(session, thread)


async def _streaming_response(generator: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(generator, media_type="text/event-stream")


@router.post("/threads/{thread_id}/runs/stream")
async def stream_chat_run(
    thread_id: UUID,
    payload: ChatRunRequest,
    session: AsyncSession = Depends(get_session),
) -> StreamingResponse:
    thread = await _ensure_thread(session, thread_id)
    runner = StubAgentRunner(session)
    run, content = await runner.prepare_run(
        thread=thread,
        run_type=ChatRunType.chat,
        user_content=payload.content,
        request_payload=payload.model_dump(exclude_none=True),
    )
    return await _streaming_response(runner.stream_response(run=run, content=content))


@router.post("/threads/{thread_id}/selection-runs/stream")
async def stream_selection_run(
    thread_id: UUID,
    payload: SelectionRunRequest,
    session: AsyncSession = Depends(get_session),
) -> StreamingResponse:
    thread = await _ensure_thread(session, thread_id)
    available_document_ids = await ThreadsRepository(session).get_effective_documents(thread)
    if payload.document_id not in available_document_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Selected document is not in the thread scope.",
        )

    project_documents = await ProjectsRepository(session).list_documents(thread.project_id)
    document = next((item for item in project_documents if item.id == payload.document_id), None)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    if document.status not in {DocumentStatus.ocr_ready, DocumentStatus.chunks_pending, DocumentStatus.indexed}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document is not ready for selection-based chat.",
        )

    try:
        selection_context = SelectionResolutionService().resolve(document=document, selection=payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    runner = StubAgentRunner(session)
    run, content = await runner.prepare_run(
        thread=thread,
        run_type=ChatRunType.selection,
        user_content=payload.text,
        request_payload=payload.model_dump(mode="json"),
        selection_context=selection_context,
    )
    return await _streaming_response(runner.stream_response(run=run, content=content))


@router.post("/threads/{thread_id}/runs/{run_id}/resume")
async def resume_run(
    thread_id: UUID,
    run_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> StreamingResponse:
    thread = await _ensure_thread(session, thread_id)
    repository = ThreadsRepository(session)
    source_run = await repository.get_run(run_id)
    if source_run is None or source_run.thread_id != thread.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")
    runner = StubAgentRunner(session)
    run, content = await runner.prepare_resume(thread=thread, source_run=source_run)
    return await _streaming_response(runner.stream_response(run=run, content=content))
