from __future__ import annotations

from typing import Literal
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.scope import ChatScope
from app.chat.context.types import PdfChatContext
from app.chat.context.model_document_status import model_document_status
from app.chat.context.project_document_context_types import DocumentSummary
from app.documents.models import Document
from app.projects.repository import ProjectsRepository

RetrievalScope = Literal["project", "current_pdf", "document"]


def context_to_scope(context: PdfChatContext | None) -> ChatScope:
    if context is None:
        raise ValueError("PDF chat tools require runtime context.")
    return ChatScope(
        project_id=UUID(context["project_id"]),
    )


async def load_project_documents(
    *, session: AsyncSession, project_id: UUID
) -> list[Document]:
    projects = ProjectsRepository(session)
    project = await projects.get(project_id)
    if project is None:
        raise ValueError("Configured project does not exist.")

    return await projects.list_documents(project_id)


async def list_project_documents_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
) -> list[DocumentSummary]:
    async with session_factory() as session:
        documents = await load_project_documents(
            session=session, project_id=scope.project_id
        )
    return [
        DocumentSummary(
            id=str(document.id),
            title=document.title,
            status=model_document_status(
                document.status.value,
                has_ocr_markdown=bool(
                    document.artifact and document.artifact.ocr_markdown_sha256
                ),
            ),
        )
        for document in documents
    ]


def resolve_retrieval_document_id(
    context: PdfChatContext | None,
    scope: RetrievalScope | None,
    document_id: str | None,
) -> str | None:
    return _resolve_scoped_document_id(
        context,
        scope,
        document_id,
        tool_name="retrieve_project_context",
    )


def resolve_statement_search_document_id(
    context: PdfChatContext | None,
    document_id: str | None,
) -> str:
    normalized_document_id = _normalize_document_id(document_id)
    if normalized_document_id is not None:
        return normalized_document_id
    try:
        return _resolve_current_pdf_document_id(context)
    except ValueError as exc:
        raise ValueError(
            "statement_search requires a document_id when no current PDF is open. "
            "Provide document_id explicitly or call list_project_documents first."
        ) from exc


def _resolve_scoped_document_id(
    context: PdfChatContext | None,
    scope: RetrievalScope | None,
    document_id: str | None,
    *,
    tool_name: str,
) -> str | None:
    normalized_document_id = _normalize_document_id(document_id)
    if scope is None:
        return normalized_document_id

    if scope == "project":
        if normalized_document_id is not None:
            raise ValueError(f"{tool_name} scope='project' cannot include document_id.")
        return None

    if scope == "current_pdf":
        if normalized_document_id is not None:
            raise ValueError(
                f"{tool_name} scope='current_pdf' cannot include document_id."
            )
        return _resolve_current_pdf_document_id(context)

    if scope == "document":
        if normalized_document_id is None:
            raise ValueError(f"{tool_name} scope='document' requires document_id.")
        return normalized_document_id

    raise ValueError(f"{tool_name} scope must be project, current_pdf, or document.")


def resolve_read_file_document_id(
    context: PdfChatContext | None,
    document_id: str | None,
) -> str:
    normalized_document_id = _normalize_document_id(document_id)
    if normalized_document_id is not None:
        return normalized_document_id
    try:
        return _resolve_current_pdf_document_id(context)
    except ValueError as exc:
        raise ValueError(
            "read_file requires a document_id when no current PDF is open. "
            "Provide document_id explicitly or call list_project_documents first."
        ) from exc


def _resolve_current_pdf_document_id(context: PdfChatContext | None) -> str:
    current_document_id = None
    if context is not None:
        current_document_id = _normalize_document_id(
            context.get("currentPdfDocumentId")
        )
    if current_document_id is not None:
        return current_document_id
    raise ValueError(
        "No current PDF is open. Provide document_id explicitly or call "
        "list_project_documents first."
    )


def _normalize_document_id(document_id: object) -> str | None:
    if isinstance(document_id, str) and document_id.strip():
        return document_id.strip()
    return None
