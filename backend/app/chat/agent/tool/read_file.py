"""Read bounded document-text windows for PDF chat tools.

The model sees one-indexed line labels and pages through source lines with
next_offset. Long source lines may be split for display without changing the
source-line pagination contract. The selected text representation is internal
and remains pinned for the lifetime of one assistant run.
"""

from __future__ import annotations

import asyncio
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.document_access import require_project_document
from app.chat.agent.tool.errors import ModelToolInputError, ModelToolUnavailableError
from app.chat.agent.tool.read_file_source import (
    ReadFileSource,
    ReadFileSourceRegistry,
)
from app.chat.agent.tool.types import ReadFileResult, ReadFileSourceArtifact
from app.chat.context.read_file_limits import (
    DEFAULT_READ_FILE_LIMIT,
    MAX_READ_FILE_LIMIT,
)
from app.documents.alignment.reader import AlignmentUnavailableError
from app.documents.alignment.resolver import (
    MarkdownGeometrySpan,
    resolve_geometry_for_markdown_spans,
)
from app.documents.regions import preferred_citation_target
from app.documents.repositories.documents import DocumentsRepository
from app.line_window import (
    MAX_LINE_WINDOW_LINE_CHARS,
    MAX_LINE_WINDOW_TOTAL_CHARS,
    render_line_window,
)
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLineIndexBuildError,
    build_pdf_line_index,
)

MAX_READ_FILE_LINE_CHARS = MAX_LINE_WINDOW_LINE_CHARS
MAX_READ_FILE_TOTAL_CHARS = MAX_LINE_WINDOW_TOTAL_CHARS
DOCUMENT_TEXT_UNAVAILABLE_MESSAGE = (
    "Document text is unavailable. Choose another project document or answer with "
    "a text-unavailable caveat."
)


class DocumentTextUnavailableError(ModelToolUnavailableError):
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

    result, _source, _artifact = await _read_file_impl(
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
) -> tuple[ReadFileResult, ReadFileSource, ReadFileSourceArtifact]:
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
        raise ModelToolInputError(
            f"Document read offset {offset} is beyond end of document "
            f"({total_lines} lines total)."
        )

    window = render_line_window(
        list(source.lines), offset=offset, limit=effective_limit
    )
    return (
        {
            "next_offset": window.next_offset,
            "text": window.text,
        },
        source,
        {
            "documentId": str(resolved_document_id),
            "title": title,
            "requestedOffset": offset,
            "requestedLimit": effective_limit,
            "totalLines": total_lines,
            "startLine": offset,
            "endLine": window.end_line,
            "truncatedBy": window.truncated_by,
            "source": None,
        },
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
            if document.ocr_revision is None:
                raise RuntimeError("OCR Markdown is missing its revision provenance.")
            source = ReadFileSource(
                kind="ocr_markdown",
                title=document.title,
                lines=tuple(markdown.splitlines()),
                markdown=markdown,
                ocr_revision=document.ocr_revision,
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
) -> tuple[ReadFileResult, ReadFileSourceArtifact]:
    """Read document text and resolve its exact OCR-backed navigation range."""

    result, source, artifact = await _read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=document_id,
        offset=offset,
        limit=limit,
        source_registry=source_registry,
    )
    if source.kind == "raw_pdf_text":
        return result, artifact

    markdown = source.markdown
    if markdown is None:
        raise RuntimeError("Pinned OCR read source is missing canonical Markdown.")
    if source.ocr_revision is None:
        raise RuntimeError("Pinned OCR read source is missing revision provenance.")
    resolved_document_id = UUID(artifact["documentId"])
    async with session_factory() as session:
        window_start, window_end = _markdown_line_window_offsets(
            markdown,
            start_line=artifact["startLine"],
            end_line=artifact["endLine"],
        )
        try:
            resolved = (
                await resolve_geometry_for_markdown_spans(
                    resolved_document_id,
                    [MarkdownGeometrySpan(window_start, window_end)],
                    session=session,
                    expected_ocr_revision=source.ocr_revision,
                )
            )[0]
        except AlignmentUnavailableError:
            return result, artifact

    target = preferred_citation_target(
        page_indices=sorted(
            {
                region.page_index
                for region in (*resolved.pdf_regions, *resolved.line_regions)
            }
        ),
        line_regions=resolved.line_regions,
        pdf_regions=resolved.pdf_regions,
    )
    if target is None or target["kind"] != "lines":
        return result, artifact
    artifact["source"] = {
        "citationId": (
            f"{resolved_document_id}:read:{artifact['startLine']}-{artifact['endLine']}"
        ),
        "documentId": str(resolved_document_id),
        "title": artifact["title"],
        "startLine": artifact["startLine"],
        "endLine": artifact["endLine"],
        "target": target,
    }
    return result, artifact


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
    "MAX_READ_FILE_TOTAL_CHARS",
    "read_file_impl",
    "read_file_with_sources_impl",
]
