from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.prebuilt.tool_node import ToolRuntime
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.db.session import get_session_factory
from app.langgraph.scope import ChatScope
from app.langgraph.types import (
    DocumentSummary,
    PdfChatContext,
    SelectionInput,
    SelectionToolResult,
)
from app.models.document import Document
from app.models.enums import DocumentStatus
from app.repositories.projects import ProjectsRepository
from app.schemas.selection import SelectionRunRequest
from app.services.retrieval import RetrievalResult, RetrievalService
from app.services.selection_resolution import SelectionResolutionService


def context_to_scope(context: PdfChatContext | None) -> ChatScope:
    if context is None:
        raise ValueError("PDF chat tools require runtime context.")
    return ChatScope(
        project_id=UUID(context["project_id"]),
        document_ids=[UUID(document_id) for document_id in context["document_ids"]],
    )


async def load_scope_documents(*, session: AsyncSession, scope: ChatScope) -> list[Document]:
    projects = ProjectsRepository(session)
    project = await projects.get(scope.project_id)
    if project is None:
        raise ValueError("Configured project does not exist.")

    documents = await projects.list_documents(scope.project_id)
    if not scope.document_ids:
        return documents

    allowed_ids = {document.id for document in documents}
    missing = [str(document_id) for document_id in scope.document_ids if document_id not in allowed_ids]
    if missing:
        raise ValueError(f"Documents are not linked to the configured project: {', '.join(missing)}")

    selected_ids = set(scope.document_ids)
    return [document for document in documents if document.id in selected_ids]


async def list_scope_documents_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
) -> list[DocumentSummary]:
    async with session_factory() as session:
        documents = await load_scope_documents(session=session, scope=scope)
    return [
        DocumentSummary(
            id=str(document.id),
            title=document.title,
            status=document.status.value,
            has_ocr=bool(document.artifact and document.artifact.ocr_markdown),
        )
        for document in documents
    ]


async def retrieve_scoped_context_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
    query: str,
    limit: int = 5,
) -> list[dict[str, Any]]:
    async with session_factory() as session:
        documents = await load_scope_documents(session=session, scope=scope)
        retrieval_results = await RetrievalService(session).retrieve(
            query=query,
            document_ids=[document.id for document in documents],
            limit=limit,
        )
    return [_serialize_retrieval_result(item) for item in retrieval_results]


async def resolve_active_selection_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
    selection: SelectionInput | None,
) -> SelectionToolResult:
    if selection is None:
        return {
            "selection_available": False,
            "message": "No active PDF selection is available for this turn.",
        }

    async with session_factory() as session:
        documents = await load_scope_documents(session=session, scope=scope)
        selection_document_id = UUID(selection["document_id"])
        available_ids = {document.id for document in documents}
        if selection_document_id not in available_ids:
            raise ValueError("Selected document is not in the configured chat scope.")

        statement_ready = {DocumentStatus.ocr_ready, DocumentStatus.chunks_pending, DocumentStatus.indexed}
        document = next(document for document in documents if document.id == selection_document_id)
        if document.status not in statement_ready:
            raise ValueError("Selected document is not ready for selection-based chat.")

        payload = SelectionRunRequest.model_validate(selection)
        resolved = await SelectionResolutionService().resolve_with_alignment(
            document=document,
            pages=payload.pages,
            raw_text=payload.raw_pdf_text or payload.text,
            session=session,
        )

    matched_page_indices = resolved.get("matched_page_indices", [])
    matched_blocks_by_page = resolved.get("matched_blocks_by_page", [])
    matched_block_indices = [
        block_index
        for page in matched_blocks_by_page
        for block_index in page.get("block_indices", [])
        if isinstance(block_index, int)
    ]

    return {
        "selection_available": True,
        "document_id": str(resolved["document_id"]),
        "matched_page_index": matched_page_indices[0] if matched_page_indices else -1,
        "matched_page_indices": matched_page_indices,
        "matched_block_indices": matched_block_indices,
        "matched_blocks_by_page": matched_blocks_by_page,
        "snippet": resolved["text"],
        "source_offsets": resolved["source_offsets"],
        "text_match_score": resolved["text_match_score"],
    }


async def get_document_context_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
    document_id: str,
    chunk_id: str | None = None,
    max_chars: int = 1200,
) -> dict[str, Any]:
    requested_document_id = UUID(document_id)
    async with session_factory() as session:
        documents = await load_scope_documents(session=session, scope=scope)
        available_ids = {document.id for document in documents}
        if requested_document_id not in available_ids:
            raise ValueError("Requested document is not in the configured chat scope.")

        document = await session.scalar(
            select(Document)
            .options(selectinload(Document.artifact), selectinload(Document.chunks))
            .where(Document.id == requested_document_id)
        )
        if document is None:
            raise ValueError("Requested document does not exist.")

    if chunk_id:
        chunk = next((item for item in document.chunks if item.chunk_id == chunk_id), None)
        if chunk is None:
            raise ValueError(f"Chunk '{chunk_id}' was not found for the requested document.")
        return {
            "document_id": str(document.id),
            "title": document.title,
            "chunk_id": chunk.chunk_id,
            "text": chunk.text[:max_chars],
            "source_offsets": chunk.source_offsets,
            "metadata": chunk.metadata_json,
        }

    markdown = document.artifact.ocr_markdown if document.artifact else None
    if markdown:
        return {
            "document_id": str(document.id),
            "title": document.title,
            "content_type": "ocr_markdown",
            "text": markdown[:max_chars],
        }

    preview_chunks = [
        {
            "chunk_id": item.chunk_id,
            "text": item.text[: min(max_chars, 400)],
            "source_offsets": item.source_offsets,
            "metadata": item.metadata_json,
        }
        for item in document.chunks[:3]
    ]
    return {
        "document_id": str(document.id),
        "title": document.title,
        "content_type": "chunks",
        "chunks": preview_chunks,
    }


def build_pdf_chat_tools(
    *,
    session_factory_provider: Callable[[], async_sessionmaker[AsyncSession]] = get_session_factory,
) -> list[Any]:
    @tool
    async def list_scoped_documents(
        runtime: ToolRuntime,
    ) -> list[dict[str, Any]]:
        """List the documents available in the current project/document scope."""
        scope = context_to_scope(cast(PdfChatContext | None, runtime.context))
        documents = await list_scope_documents_impl(
            session_factory=session_factory_provider(),
            scope=scope,
        )
        return [
            {
                "id": document.id,
                "title": document.title,
                "status": document.status,
                "has_ocr": document.has_ocr,
            }
            for document in documents
        ]

    @tool
    async def retrieve_scoped_context(
        query: str,
        runtime: ToolRuntime,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve the most relevant chunk or OCR snippets for a query within the current scope."""
        scope = context_to_scope(cast(PdfChatContext | None, runtime.context))
        return await retrieve_scoped_context_impl(
            session_factory=session_factory_provider(),
            scope=scope,
            query=query,
            limit=limit,
        )

    @tool
    async def inspect_active_selection(
        runtime: ToolRuntime,
    ) -> SelectionToolResult:
        """Inspect the active PDF selection from the current chat turn, if one was provided."""
        context = cast(PdfChatContext | None, runtime.context)
        scope = context_to_scope(context)
        return await resolve_active_selection_impl(
            session_factory=session_factory_provider(),
            scope=scope,
            selection=context["selection"] if context else None,
        )

    @tool
    async def get_document_context(
        document_id: str,
        runtime: ToolRuntime,
        chunk_id: str | None = None,
        max_chars: int = 1200,
    ) -> dict[str, Any]:
        """Fetch detailed OCR or chunk context for a scoped document."""
        scope = context_to_scope(cast(PdfChatContext | None, runtime.context))
        return await get_document_context_impl(
            session_factory=session_factory_provider(),
            scope=scope,
            document_id=document_id,
            chunk_id=chunk_id,
            max_chars=max_chars,
        )

    return [
        list_scoped_documents,
        retrieve_scoped_context,
        inspect_active_selection,
        get_document_context,
    ]


def _serialize_retrieval_result(item: RetrievalResult) -> dict[str, Any]:
    return {
        "document_id": str(item.document_id),
        "chunk_id": item.chunk_id,
        "score": item.score,
        "text": item.text,
    }
