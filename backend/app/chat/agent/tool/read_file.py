"""Read bounded document-text windows for PDF chat tools.

The model sees one-indexed line labels and pages through source lines with
next_offset. Long source lines may be split for display without changing the
source-line pagination contract. The selected text representation is internal
and remains pinned for the lifetime of one assistant run.
"""

from __future__ import annotations

import asyncio
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.artifacts import (
    retrieval_citation_refs,
    retrieval_source_artifact,
)
from app.chat.agent.tool.document_access import require_project_document
from app.chat.agent.tool.read_file_source import (
    ReadFileSource,
    ReadFileSourceRegistry,
)
from app.chat.agent.tool.types import ReadFileResult, RetrievalSourceArtifact
from app.chat.context.read_file_limits import (
    DEFAULT_READ_FILE_LIMIT,
    MAX_READ_FILE_LIMIT,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.documents.repositories.documents import DocumentsRepository
from app.line_window import (
    MAX_LINE_WINDOW_LINE_CHARS,
    MAX_LINE_WINDOW_TOTAL_CHARS,
    render_line_window,
)
from app.rag.models import DocumentChunk
from app.rag.retrieval import resolve_current_retrieval_geometry
from app.rag.retrieval_results import retrieval_result_from_persisted_chunk
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLineIndexBuildError,
    build_pdf_line_index,
)

MAX_READ_FILE_LINE_CHARS = MAX_LINE_WINDOW_LINE_CHARS
MAX_READ_FILE_TOTAL_CHARS = MAX_LINE_WINDOW_TOTAL_CHARS
MAX_READ_FILE_SOURCE_COUNT = 20
MAX_READ_FILE_SOURCE_ARTIFACT_BYTES = 32 * 1024

DOCUMENT_TEXT_UNAVAILABLE_MESSAGE = "could not read this file"


class DocumentTextUnavailableError(ValueError):
    """The authorized document has no currently readable text representation."""


async def read_file_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    project_id: UUID,
    document_id: str,
    offset: int = 1,
    limit: int = DEFAULT_READ_FILE_LIMIT,
    source_registry: ReadFileSourceRegistry | None = None,
) -> ReadFileResult:
    """Return a project-authorized document-text slice with bounded text size."""

    result, _source = await _read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=document_id,
        offset=offset,
        limit=limit,
        source_registry=source_registry,
    )
    return result


async def _read_file_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    project_id: UUID,
    document_id: str,
    offset: int,
    limit: int,
    source_registry: ReadFileSourceRegistry | None,
) -> tuple[ReadFileResult, ReadFileSource]:
    if offset < 1:
        raise ValueError("Document read offset must be greater than or equal to 1.")
    if limit < 1:
        raise ValueError("Document read limit must be greater than or equal to 1.")

    effective_limit = min(limit, MAX_READ_FILE_LIMIT)
    registry = source_registry or ReadFileSourceRegistry()
    resolved_document_id, title, source = await _authorized_read_source(
        session_factory=session_factory,
        project_id=project_id,
        document_id=document_id,
        source_registry=registry,
    )
    total_lines = len(source.lines)
    if offset > total_lines:
        raise ValueError(
            f"Document read offset {offset} is beyond end of document "
            f"({total_lines} lines total)."
        )

    window = render_line_window(
        list(source.lines), offset=offset, limit=effective_limit
    )
    return (
        {
            "document_id": str(resolved_document_id),
            "title": title,
            "line_numbering": "1-indexed",
            "offset": offset,
            "limit": effective_limit,
            "total_lines": total_lines,
            "start_line": offset,
            "end_line": window.end_line,
            "has_more": window.has_more,
            "next_offset": window.next_offset,
            "truncated_by": window.truncated_by,
            "text": window.text,
        },
        source,
    )


async def _authorized_read_source(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    project_id: UUID,
    document_id: str,
    source_registry: ReadFileSourceRegistry,
) -> tuple[UUID, str, ReadFileSource]:
    # Authorization remains the first database operation on every call, including
    # reads satisfied from the response-scoped source registry.
    async with session_factory() as session:
        requested_document_id = await require_project_document(
            session,
            project_id=project_id,
            document_id=document_id,
        )

    pinned = source_registry.get(requested_document_id)
    if pinned is not None:
        return requested_document_id, pinned.title, pinned

    async with source_registry.lock_for(requested_document_id):
        pinned = source_registry.get(requested_document_id)
        if pinned is not None:
            return requested_document_id, pinned.title, pinned

        async with session_factory() as session:
            document = await DocumentsRepository(session).get_for_text_read(
                requested_document_id
            )
        if document is None:
            raise ValueError("Requested document does not exist.")

        markdown = document.ocr_markdown
        if markdown is not None and markdown.strip():
            source = ReadFileSource(
                kind="ocr_markdown",
                title=document.title,
                lines=tuple(markdown.splitlines()),
                markdown=markdown,
            )
        else:
            source = await _raw_pdf_read_source(
                title=document.title,
                source_pdf=document.source_pdf,
            )
        return (
            requested_document_id,
            document.title,
            source_registry.pin(requested_document_id, source),
        )


async def _raw_pdf_read_source(
    *, title: str, source_pdf: bytes | None
) -> ReadFileSource:
    if not source_pdf:
        raise DocumentTextUnavailableError(DOCUMENT_TEXT_UNAVAILABLE_MESSAGE)
    try:
        line_index = await asyncio.to_thread(build_pdf_line_index, source_pdf)
    except PdfLineIndexBuildError as exc:
        raise DocumentTextUnavailableError(DOCUMENT_TEXT_UNAVAILABLE_MESSAGE) from exc

    ordered_lines = tuple(
        line.text
        for line in sorted(line_index.lines, key=lambda item: item.global_line_index)
        if line.text
    )
    if not ordered_lines:
        raise DocumentTextUnavailableError(DOCUMENT_TEXT_UNAVAILABLE_MESSAGE)
    return ReadFileSource(
        kind="raw_pdf_text",
        title=title,
        lines=ordered_lines,
        pdf_line_index=line_index,
    )


async def read_file_with_sources_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    project_id: UUID,
    document_id: str,
    offset: int = 1,
    limit: int = DEFAULT_READ_FILE_LIMIT,
    source_registry: ReadFileSourceRegistry | None = None,
) -> tuple[ReadFileResult, RetrievalSourceArtifact]:
    """Read document text and enrich only OCR-backed windows with chunks."""

    result, source = await _read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=document_id,
        offset=offset,
        limit=limit,
        source_registry=source_registry,
    )
    if source.kind == "raw_pdf_text":
        return result, {"sources": []}

    markdown = source.markdown
    if markdown is None:
        raise RuntimeError("Pinned OCR read source is missing canonical Markdown.")
    resolved_document_id = UUID(result["document_id"])
    async with session_factory() as session:
        window_start, window_end = _markdown_line_window_offsets(
            markdown,
            start_line=result["start_line"],
            end_line=result["end_line"],
        )
        chunks = list(
            (
                await session.scalars(
                    select(DocumentChunk)
                    .join(Document, Document.id == DocumentChunk.document_id)
                    .where(
                        DocumentChunk.document_id == resolved_document_id,
                        Document.status == DocumentStatus.indexed,
                        DocumentChunk.markdown_start_offset < window_end,
                        DocumentChunk.markdown_end_offset > window_start,
                    )
                    .order_by(
                        DocumentChunk.markdown_start_offset,
                        DocumentChunk.chunk_id,
                    )
                    .limit(MAX_READ_FILE_SOURCE_COUNT)
                )
            ).all()
        )

        retrieval_results = [
            retrieval_result_from_persisted_chunk(chunk, score=0.0) for chunk in chunks
        ]
        await resolve_current_retrieval_geometry(retrieval_results, session=session)
    citation_refs = retrieval_citation_refs(retrieval_results)
    return result, retrieval_source_artifact(
        retrieval_results,
        document_titles={resolved_document_id: result["title"]},
        citation_refs=citation_refs,
        max_sources=MAX_READ_FILE_SOURCE_COUNT,
        max_serialized_bytes=MAX_READ_FILE_SOURCE_ARTIFACT_BYTES,
    )


def _markdown_line_window_offsets(
    markdown: str,
    *,
    start_line: int,
    end_line: int,
) -> tuple[int, int]:
    """Translate an inclusive one-based line window to a character span."""

    source_lines = markdown.splitlines(keepends=True)
    start = sum(len(line) for line in source_lines[: start_line - 1])
    end = sum(len(line) for line in source_lines[:end_line])
    return start, end


__all__ = [
    "DOCUMENT_TEXT_UNAVAILABLE_MESSAGE",
    "DocumentTextUnavailableError",
    "MAX_READ_FILE_LINE_CHARS",
    "MAX_READ_FILE_SOURCE_ARTIFACT_BYTES",
    "MAX_READ_FILE_SOURCE_COUNT",
    "MAX_READ_FILE_TOTAL_CHARS",
    "read_file_impl",
    "read_file_with_sources_impl",
]
