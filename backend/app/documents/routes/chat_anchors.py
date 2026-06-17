from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from app.documents.chat_anchors.service import DocumentChatAnchorService
from app.documents.repositories.documents import DocumentsRepository
from app.documents.routes.helpers import require_basic_document
from app.documents.schemas import DocumentChatAnchorCreate, DocumentChatAnchorRead
from app.documents.serialization.documents import serialize_chat_anchor

router = APIRouter()


@router.get(
    "/documents/{document_id}/chat-anchors",
    response_model=list[DocumentChatAnchorRead],
    operation_id="listDocumentChatAnchors",
)
async def list_document_chat_anchors(
    document_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> list[DocumentChatAnchorRead]:
    documents = DocumentsRepository(session)
    chat_anchors = DocumentChatAnchorRepository(session)
    await require_basic_document(documents, document_id)
    anchors = await chat_anchors.list_chat_anchors(document_id=document_id)
    return [serialize_chat_anchor(anchor) for anchor in anchors]


@router.post(
    "/documents/{document_id}/chat-anchors",
    response_model=DocumentChatAnchorRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="createDocumentChatAnchor",
)
async def create_document_chat_anchor(
    document_id: UUID,
    payload: DocumentChatAnchorCreate,
    session: AsyncSession = Depends(get_session),
) -> DocumentChatAnchorRead:
    documents = DocumentsRepository(session)
    chat_anchors = DocumentChatAnchorRepository(session)
    anchor = await DocumentChatAnchorService(documents, chat_anchors).create_anchor(
        document_id=document_id,
        payload=payload,
    )
    await session.commit()
    return serialize_chat_anchor(anchor)


@router.delete(
    "/documents/{document_id}/chat-anchors/{anchor_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="deleteDocumentChatAnchor",
)
async def delete_document_chat_anchor(
    document_id: UUID,
    anchor_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> None:
    documents = DocumentsRepository(session)
    chat_anchors = DocumentChatAnchorRepository(session)
    await DocumentChatAnchorService(documents, chat_anchors).delete_anchor(
        document_id=document_id,
        anchor_id=anchor_id,
    )
    await session.commit()
