from __future__ import annotations

from collections.abc import Callable
import json
from typing import Any, Literal
from uuid import UUID

from langchain.tools import ToolRuntime, tool
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.session import get_session_factory
from app.chat.agent.model_document_status import model_document_status
from app.chat.agent.scope import ChatScope
from app.chat.agent.types import (
    DocumentSummary,
    PdfChatContext,
    ProjectDocumentToolResult,
    ReadFileResult,
    RetrievalArtifactSource,
    RetrievalModelStatementContextResult,
    RetrievalModelResult,
    RetrievalSourceArtifact,
    StatementContextResult,
    StatementSearchResult,
    StatementSearchSourceArtifact,
)
from app.documents.models import Document
from app.documents.repository import DocumentsRepository
from app.projects.repository import ProjectsRepository
from app.rag.retrieval import RetrievalResult, RetrievalService
from app.statement_index.context import statement_context
from app.statement_index.schemas import StatementCatalogRecord
from app.statement_index.service import StatementIndexService


DEFAULT_READ_FILE_LIMIT = 200
MAX_READ_FILE_LIMIT = 2000
MAX_READ_FILE_LINE_CHARS = 5000
MAX_READ_FILE_TOTAL_CHARS = 50_000
RETRIEVAL_SNIPPET_MAX_CHARS = 320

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


async def retrieve_project_context_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
    query: str,
    document_id: str | None = None,
    limit: int = 5,
    tool_call_id: str | None = None,
) -> tuple[list[RetrievalModelResult], RetrievalSourceArtifact]:
    scoped_document_id = UUID(document_id) if document_id else None
    async with session_factory() as session:
        if scoped_document_id is not None:
            if not await ProjectsRepository(session).has_document(
                scope.project_id, scoped_document_id
            ):
                raise ValueError(
                    "Requested retrieval document is not linked to the configured project."
                )
        retrieval_results = await RetrievalService(session).retrieve(
            query=query,
            project_id=scope.project_id,
            document_id=scoped_document_id,
            limit=limit,
        )
        document_titles = await _document_titles_for_retrieval_results(
            session=session,
            results=retrieval_results,
        )
        statement_contexts = await _statement_contexts_for_retrieval_results(
            session=session,
            results=retrieval_results,
            document_titles=document_titles,
        )
        model_result = [
            retrieval_model_result(
                item,
                document_title=document_titles.get(item.document_id, "Untitled"),
                statements=statement_contexts.get(
                    (item.document_id, item.chunk_id),
                    [],
                ),
            )
            for item in retrieval_results
        ]
        artifact = retrieval_source_artifact(
            retrieval_results,
            document_titles=document_titles,
            tool_call_id=tool_call_id,
        )
        return model_result, artifact


async def statement_search_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
    query: str,
    document_id: str,
    tool_call_id: str | None = None,
) -> tuple[StatementSearchResult, StatementSearchSourceArtifact] | None:
    requested_document_id = UUID(document_id)
    async with session_factory() as session:
        if not await ProjectsRepository(session).has_document(
            scope.project_id, requested_document_id
        ):
            raise ValueError(
                "Requested statement search document is not linked to the configured project."
            )
        return await StatementIndexService(
            session
        ).search_document_statement_with_source(
            query=query,
            document_id=requested_document_id,
            tool_call_id=tool_call_id,
        )


async def read_file_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
    document_id: str,
    offset: int = 1,
    limit: int = DEFAULT_READ_FILE_LIMIT,
) -> ReadFileResult:
    requested_document_id = UUID(document_id)
    if offset < 1:
        raise ValueError("Markdown read offset must be greater than or equal to 1.")
    if limit < 1:
        raise ValueError("Markdown read limit must be greater than or equal to 1.")

    effective_limit = min(limit, MAX_READ_FILE_LIMIT)
    async with session_factory() as session:
        if not await ProjectsRepository(session).has_document(
            scope.project_id, requested_document_id
        ):
            raise ValueError(
                "Requested document is not linked to the configured project."
            )

        document = await DocumentsRepository(session).get_for_markdown_read(
            requested_document_id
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
    truncated_by: Literal["line_limit", "total_chars"] | None = None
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
    async def list_project_documents(
        runtime: ToolRuntime[PdfChatContext],
    ) -> list[ProjectDocumentToolResult]:
        """List the documents available in the current project."""
        scope = context_to_scope(runtime.context)
        documents = await list_project_documents_impl(
            session_factory=session_factory_provider(),
            scope=scope,
        )
        return [
            {
                "id": document.id,
                "title": document.title,
                "status": document.status,
            }
            for document in documents
        ]

    @tool(response_format="content_and_artifact")
    async def retrieve_project_context(
        query: str,
        runtime: ToolRuntime[PdfChatContext],
        scope: RetrievalScope | None = None,
        document_id: str | None = None,
        limit: int = 5,
    ) -> tuple[str, RetrievalSourceArtifact]:
        """Retrieve project chunks using scope='project', 'current_pdf', or 'document'.

        Write the query for document retrieval, not conversation. Preserve the
        user's intent, improve retrieval with concrete entities, acronyms,
        project names, tools, people, theorem names, and document-specific terms
        when helpful, keep it concise and retrieval-focused, and do not include
        markdown, prose, or explanations in the query.
        """
        context = runtime.context
        resolved_document_id = _resolve_retrieval_document_id(
            context, scope, document_id
        )
        chat_scope = context_to_scope(context)
        model_result, artifact = await retrieve_project_context_impl(
            session_factory=session_factory_provider(),
            scope=chat_scope,
            query=query,
            document_id=resolved_document_id,
            limit=limit,
            tool_call_id=runtime.tool_call_id,
        )
        return json.dumps(model_result), artifact

    @tool(response_format="content_and_artifact")
    async def statement_search(
        query: str,
        runtime: ToolRuntime[PdfChatContext],
        document_id: str | None = None,
    ) -> tuple[str, StatementSearchSourceArtifact | None]:
        """Look up one indexed statement by theorem/lemma/proposition name.

        Pass a statement name from retrieved metadata or references, such as
        'theorem 4.5'. Searches the current PDF by default; pass document_id
        after choosing another project document. Returns full statement/proof
        text and compact relationship names for the close/exact name match, or
        null when no matching statement name exists.
        """
        context = runtime.context
        resolved_document_id = _resolve_statement_search_document_id(
            context, document_id
        )
        chat_scope = context_to_scope(context)
        result = await statement_search_impl(
            session_factory=session_factory_provider(),
            scope=chat_scope,
            query=query,
            document_id=resolved_document_id,
            tool_call_id=runtime.tool_call_id,
        )
        if result is None:
            return json.dumps(None), None
        model_result, artifact = result
        return json.dumps(model_result), artifact

    @tool
    async def read_file(
        runtime: ToolRuntime[PdfChatContext],
        document_id: str | None = None,
        offset: int = 1,
        limit: int = DEFAULT_READ_FILE_LIMIT,
    ) -> ReadFileResult:
        """Read OCR markdown lines for a project PDF using 1-indexed pagination."""
        context = runtime.context
        resolved_document_id = _resolve_read_file_document_id(context, document_id)
        chat_scope = context_to_scope(context)
        return await read_file_impl(
            session_factory=session_factory_provider(),
            scope=chat_scope,
            document_id=resolved_document_id,
            offset=offset,
            limit=limit,
        )

    return [
        list_project_documents,
        retrieve_project_context,
        statement_search,
        read_file,
    ]


def _resolve_retrieval_document_id(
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


def _resolve_statement_search_document_id(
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


def _resolve_read_file_document_id(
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


async def _statement_contexts_for_retrieval_results(
    *,
    session: AsyncSession,
    results: list[RetrievalResult],
    document_titles: dict[UUID, str],
) -> dict[tuple[UUID, str], list[StatementContextResult]]:
    service = StatementIndexService(session)
    indices_by_document: dict[UUID, list[int]] = {}
    for item in results:
        indices = indices_by_document.setdefault(item.document_id, [])
        for statement_index in item.statement_indices:
            if statement_index not in indices:
                indices.append(statement_index)

    cache: dict[tuple[UUID, int], StatementContextResult] = {}
    for document_id, statement_indices in indices_by_document.items():
        if not statement_indices:
            continue
        statements = await service.get_statements_by_indices(
            document_id=document_id,
            statement_indices=statement_indices,
        )
        statement_names_by_index = _statement_names_by_index(
            await service.list_catalog_by_document(document_id=document_id)
        )
        for statement in statements:
            context = statement_context(
                statement,
                document_title=document_titles.get(document_id),
            )
            context["reference_names"] = _relationship_names(
                statement.references,
                statement_names_by_index=statement_names_by_index,
            )
            context["used_by_names"] = _relationship_names(
                statement.used_by,
                statement_names_by_index=statement_names_by_index,
            )
            context.pop("references", None)
            context.pop("used_by", None)
            cache[(document_id, statement.statement_index)] = context

    output: dict[tuple[UUID, str], list[StatementContextResult]] = {}
    for item in results:
        contexts: list[StatementContextResult] = []
        for statement_index in item.statement_indices:
            key = (item.document_id, statement_index)
            context = cache.get(key)
            if context is not None:
                contexts.append(context)
        output[(item.document_id, item.chunk_id)] = contexts
    return output


def _statement_names_by_index(
    catalog: list[StatementCatalogRecord],
) -> dict[int, str]:
    return {
        statement.statement_index: statement.name
        for statement in catalog
        if statement.name
    }


def _relationship_names(
    pointers: list[int],
    *,
    statement_names_by_index: dict[int, str],
) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for pointer in pointers:
        name = statement_names_by_index.get(pointer)
        if not name or name in seen:
            continue
        seen.add(name)
        output.append(name)
    return output


async def _document_titles_for_retrieval_results(
    *,
    session: AsyncSession,
    results: list[RetrievalResult],
) -> dict[UUID, str]:
    document_ids = list(dict.fromkeys(item.document_id for item in results))
    if not document_ids:
        return {}
    rows = await session.execute(
        select(Document.id, Document.title).where(Document.id.in_(document_ids))
    )
    return {UUID(str(document_id)): title for document_id, title in rows.all()}


def _citation_id(document_id: str, chunk_id: str) -> str:
    return f"{document_id}:chunk:{chunk_id}"


def retrieval_model_result(
    item: RetrievalResult,
    *,
    document_title: str,
    statements: list[StatementContextResult] | None = None,
) -> RetrievalModelResult:
    document_id = str(item.document_id)
    return {
        "document_id": document_id,
        "document_title": document_title,
        "chunk_id": item.chunk_id,
        "citation_id": _citation_id(document_id, item.chunk_id),
        "score": item.score,
        "text": item.text,
        "markdown_location": {
            "start_line": item.markdown_start_line,
            "end_line": item.markdown_end_line,
            "start_offset": item.markdown_start_offset,
            "end_offset": item.markdown_end_offset,
        },
        "statements": [
            retrieval_model_statement_context(statement)
            for statement in (statements or [])
        ],
    }


def retrieval_model_statement_context(
    statement: StatementContextResult,
) -> RetrievalModelStatementContextResult:
    return {
        "name": statement["name"],
        "statement_type": statement["statement_type"],
        "author_label": statement["author_label"],
        "system_number": statement["system_number"],
        "reference_names": statement.get("reference_names", []),
        "used_by_names": statement.get("used_by_names", []),
        "markdown_location": {
            "start_line": statement["markdown_start_line"],
            "end_line": statement["markdown_end_line"],
        },
    }


def retrieval_source_artifact(
    results: list[RetrievalResult],
    *,
    document_titles: dict[UUID, str],
    tool_call_id: str | None,
) -> RetrievalSourceArtifact:
    return {
        "toolCallId": tool_call_id,
        "sources": [
            retrieval_artifact_source(
                item,
                document_title=document_titles.get(item.document_id, "Untitled"),
            )
            for item in results
        ],
    }


def retrieval_artifact_source(
    item: RetrievalResult,
    *,
    document_title: str,
) -> RetrievalArtifactSource:
    document_id = str(item.document_id)
    citation_id = _citation_id(document_id, item.chunk_id)
    return {
        "sourceId": citation_id,
        "documentId": document_id,
        "documentTitle": document_title,
        "chunkId": item.chunk_id,
        "citationId": citation_id,
        "title": document_title,
        "pageIndices": item.page_indices,
        "markdownStartLine": item.markdown_start_line,
        "markdownEndLine": item.markdown_end_line,
        "line_regions": item.line_regions,
        "pdf_regions": item.pdf_regions,
        "snippet": _retrieval_snippet(item.text),
    }


def _retrieval_snippet(text: str | None) -> str | None:
    if not text:
        return None
    normalized = " ".join(text.split())
    if len(normalized) <= RETRIEVAL_SNIPPET_MAX_CHARS:
        return normalized
    return f"{normalized[: RETRIEVAL_SNIPPET_MAX_CHARS - 3].rstrip()}..."
