from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.repositories.documents import DocumentsRepository
from app.schemas.documents import DocumentRead

router = APIRouter()


def _serialize_document(document, project_ids: list[UUID]) -> DocumentRead:
    return DocumentRead.model_validate(document).model_copy(update={"project_ids": project_ids})


@router.get("/documents", response_model=list[DocumentRead])
async def list_documents(session: AsyncSession = Depends(get_session)) -> list[DocumentRead]:
    repository = DocumentsRepository(session)
    documents = await repository.list()
    serialized: list[DocumentRead] = []
    for document in documents:
        project_ids = [link.project_id for link in document.project_links]
        if not project_ids:
            project_ids = await repository.list_project_ids(document.id)
        serialized.append(_serialize_document(document, project_ids))
    return serialized


@router.get("/documents/{document_id}", response_model=DocumentRead)
async def get_document(document_id: UUID, session: AsyncSession = Depends(get_session)) -> DocumentRead:
    repository = DocumentsRepository(session)
    document = await repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    project_ids = await repository.list_project_ids(document.id)
    return _serialize_document(document, project_ids)
