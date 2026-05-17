from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast
from uuid import UUID

from langchain_core.tools import tool
from langgraph.prebuilt.tool_node import ToolRuntime
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.db.session import get_session_factory
from app.chat.graph.scope import ChatScope
from app.chat.graph.types import (
    DocumentSummary,
    PdfChatContext,
)
from app.documents.models import Document
from app.projects.repository import ProjectsRepository
from app.rag.retrieval import RetrievalResult, RetrievalService


DEFAULT_READ_FILE_LIMIT = 200
MAX_READ_FILE_LIMIT = 2000
MAX_READ_FILE_LINE_CHARS = 5000
MAX_READ_FILE_TOTAL_CHARS = 50_000


def context_to_scope(context: PdfChatContext | None) -> ChatScope:
    if context is None:
        raise ValueError("PDF chat tools require runtime context.")
    return ChatScope(
        project_id=UUID(context["project_id"]),
        document_ids=[UUID(document_id) for document_id in context["document_ids"]],
    )


async def load_scope_documents(
    *, session: AsyncSession, scope: ChatScope
) -> list[Document]:
    projects = ProjectsRepository(session)
    project = await projects.get(scope.project_id)
    if project is None:
        raise ValueError("Configured project does not exist.")

    documents = await projects.list_documents(scope.project_id)
    if not scope.document_ids:
        return documents

    allowed_ids = {document.id for document in documents}
    missing = [
        str(document_id)
        for document_id in scope.document_ids
        if document_id not in allowed_ids
    ]
    if missing:
        raise ValueError(
            f"Documents are not linked to the configured project: {', '.join(missing)}"
        )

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
        chunk = next(
            (item for item in document.chunks if item.chunk_id == chunk_id), None
        )
        if chunk is None:
            raise ValueError(
                f"Chunk '{chunk_id}' was not found for the requested document."
            )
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


async def read_file_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
    document_id: str,
    offset: int = 1,
    limit: int = DEFAULT_READ_FILE_LIMIT,
) -> dict[str, Any]:
    requested_document_id = UUID(document_id)
    if offset < 1:
        raise ValueError("Markdown read offset must be greater than or equal to 1.")
    if limit < 1:
        raise ValueError("Markdown read limit must be greater than or equal to 1.")

    effective_limit = min(limit, MAX_READ_FILE_LIMIT)
    async with session_factory() as session:
        documents = await load_scope_documents(session=session, scope=scope)
        available_ids = {document.id for document in documents}
        if requested_document_id not in available_ids:
            raise ValueError("Requested document is not in the configured chat scope.")

        document = await session.scalar(
            select(Document)
            .options(selectinload(Document.artifact))
            .where(Document.id == requested_document_id)
        )
        if document is None:
            raise ValueError("Requested document does not exist.")

    markdown = document.artifact.ocr_markdown if document.artifact else None
    if not markdown:
        raise ValueError("Requested document does not have OCR markdown available.")

    lines = markdown.splitlines()
    total_lines = len(lines)
    if offset > total_lines:
        raise ValueError(
            f"Markdown read offset {offset} is beyond end of document ({total_lines} lines total)."
        )

    start_index = offset - 1
    rendered_lines: list[str] = []
    rendered_chars = 0
    next_line_number = offset
    truncated_by: str | None = None
    source_lines_read = 0
    for line_number, line in enumerate(lines[start_index:], start=offset):
        if source_lines_read >= effective_limit:
            truncated_by = "line_limit"
            next_line_number = line_number
            break

        rendered_lines_for_source = _format_file_read_lines(line_number, line)
        additional_chars = _additional_rendered_chars(
            existing_line_count=len(rendered_lines),
            new_lines=rendered_lines_for_source,
        )
        if rendered_chars + additional_chars > MAX_READ_FILE_TOTAL_CHARS:
            truncated_by = "total_chars"
            if rendered_lines:
                next_line_number = line_number
                break

            rendered_line = _format_total_char_truncated_line(line_number, line)
            rendered_lines.append(rendered_line)
            rendered_chars = len(rendered_line)
            source_lines_read += 1
            next_line_number = line_number + 1
            break

        rendered_lines.extend(rendered_lines_for_source)
        rendered_chars += additional_chars
        source_lines_read += 1
        next_line_number = line_number + 1

    has_more = next_line_number <= total_lines
    return {
        "document_id": str(document.id),
        "title": document.title,
        "content_type": "ocr_markdown",
        "line_numbering": "1-indexed",
        "offset": offset,
        "limit": effective_limit,
        "total_lines": total_lines,
        "start_line": offset,
        "end_line": next_line_number - 1,
        "has_more": has_more,
        "next_offset": next_line_number if has_more else None,
        "truncated_by": truncated_by,
        "text": "\n".join(rendered_lines),
    }


def build_pdf_chat_tools(
    *,
    session_factory_provider: Callable[
        [], async_sessionmaker[AsyncSession]
    ] = get_session_factory,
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

    @tool
    async def read_file(
        runtime: ToolRuntime,
        document_id: str | None = None,
        offset: int = 1,
        limit: int = DEFAULT_READ_FILE_LIMIT,
    ) -> dict[str, Any]:
        """Read OCR markdown lines for a scoped PDF using 1-indexed pagination."""
        context = cast(PdfChatContext | None, runtime.context)
        resolved_document_id = _resolve_read_file_document_id(context, document_id)
        scope = context_to_scope(context)
        return await read_file_impl(
            session_factory=session_factory_provider(),
            scope=scope,
            document_id=resolved_document_id,
            offset=offset,
            limit=limit,
        )

    return [
        list_scoped_documents,
        retrieve_scoped_context,
        get_document_context,
        read_file,
    ]


def _resolve_read_file_document_id(
    context: PdfChatContext | None,
    document_id: str | None,
) -> str:
    if document_id:
        return document_id
    current_document_id = (context or {}).get("currentPdfDocumentId")
    if isinstance(current_document_id, str) and current_document_id.strip():
        return current_document_id.strip()
    raise ValueError(
        "read_file requires a document_id when no current PDF is open. "
        "Provide document_id explicitly or call list_scoped_documents first."
    )


def _format_file_read_lines(line_number: int, line: str) -> list[str]:
    if len(line) <= MAX_READ_FILE_LINE_CHARS:
        return [f"{line_number:05d} | {line}"]

    rendered_lines: list[str] = []
    for chunk_index, start in enumerate(range(0, len(line), MAX_READ_FILE_LINE_CHARS)):
        marker = (
            f"{line_number:05d}"
            if chunk_index == 0
            else f"{line_number:05d}.{chunk_index}"
        )
        rendered_lines.append(
            f"{marker} | {line[start : start + MAX_READ_FILE_LINE_CHARS]}"
        )
    return rendered_lines


def _additional_rendered_chars(
    *,
    existing_line_count: int,
    new_lines: list[str],
) -> int:
    total = 0
    for index, rendered_line in enumerate(new_lines):
        separator_chars = 1 if existing_line_count > 0 or index > 0 else 0
        total += separator_chars + len(rendered_line)
    return total


def _format_total_char_truncated_line(line_number: int, line: str) -> str:
    prefix = f"{line_number:05d} | "
    marker = "... [line truncated to fit read_file total char limit]"
    available_chars = max(MAX_READ_FILE_TOTAL_CHARS - len(prefix) - len(marker), 0)
    return f"{prefix}{line[:available_chars]}{marker}"


def _serialize_retrieval_result(item: RetrievalResult) -> dict[str, Any]:
    return {
        "document_id": str(item.document_id),
        "chunk_id": item.chunk_id,
        "score": item.score,
        "text": item.text,
    }
