"""Read bounded document-text windows for PDF chat tools.

Application readers and tools use one-based source lines. Only the Deep Agents
backend adapter translates its protocol offsets at the boundary.
Each call loads the current representation and keeps its text and provenance
together through rendering and optional geometry resolution.
"""

from __future__ import annotations

import asyncio
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.document_access import require_project_document
from app.chat.agent.tool.errors import ModelToolInputError, ModelToolUnavailableError
from app.chat.agent.tool.read_file_source import ReadFileSource
from app.chat.agent.tool.read_file_location import resolve_document_location
from app.chat.read_file_location import DocumentHeadingLocation, PdfPageLocation
from app.chat.agent.tool.types import ReadFileModelContent, ReadFileSourceArtifact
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
    start_line: int = 1,
    limit: int = DEFAULT_READ_FILE_LIMIT,
) -> ReadFileModelContent:
    """Return a project-authorized document-text slice with bounded text size."""

    result, _source, _artifact = await _read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=document_id,
        start_line=start_line,
        limit=limit,
    )
    return result


async def _read_file_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    project_id: UUID,
    document_id: str,
    start_line: int,
    limit: int,
    location: PdfPageLocation | DocumentHeadingLocation | None = None,
) -> tuple[ReadFileModelContent, ReadFileSource, ReadFileSourceArtifact]:
    if start_line < 1:
        raise ModelToolInputError("Document read start_line must be at least 1.")
    if limit < 1:
        raise ModelToolInputError(
            "Document read limit must be greater than or equal to 1."
        )

    effective_limit = min(limit, MAX_READ_FILE_LIMIT)
    resolved_document_id, title, source = await _authorized_read_source(
        session_factory=session_factory,
        project_id=project_id,
        document_id=document_id,
    )
    if location is not None:
        if start_line != 1:
            raise ModelToolInputError(
                "Use a location or a continuation start_line, not both."
            )
        start_line = await resolve_document_location(
            session_factory=session_factory,
            document_id=resolved_document_id,
            source=source,
            location=location,
        )
    total_lines = len(source.lines)
    if start_line > total_lines:
        raise ModelToolInputError(
            f"Document read start_line {start_line} is beyond end of document "
            f"({total_lines} lines total). Choose a start_line from 1 to {total_lines}, or restart at 1."
        )

    window = render_line_window(
        list(source.lines), start_line=start_line, limit=effective_limit
    )
    return (
        {
            "source": "project",
            "title": title,
            "next_line": window.next_line,
            "text": window.text,
        },
        source,
        {
            "kind": "project",
            "documentId": str(resolved_document_id),
            "title": title,
            "requestedStartLine": start_line,
            "effectiveLimit": effective_limit,
            "totalLines": total_lines,
            "startLine": start_line,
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
) -> tuple[UUID, str, ReadFileSource]:
    # Every call authorizes and loads current content. Updates can shift the
    # continuation position; this call's text and geometry share one provenance.
    async with session_factory() as session:
        requested_document_id = await require_project_document(
            session, project_id=project_id, document_id=document_id
        )
        document = await DocumentsRepository(session).get_for_text_read(
            requested_document_id
        )
    if document is None:
        raise ModelToolInputError(
            "Document is no longer available. Use ls to choose an available document path."
        )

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
            title=document.title, source_pdf=document.source_pdf
        )
    return requested_document_id, document.title, source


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
    start_line: int = 1,
    limit: int = DEFAULT_READ_FILE_LIMIT,
    location: PdfPageLocation | DocumentHeadingLocation | None = None,
) -> tuple[ReadFileModelContent, ReadFileSourceArtifact]:
    """Read document text and resolve its exact OCR-backed navigation range."""

    result, source, artifact = await _read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=document_id,
        start_line=start_line,
        limit=limit,
        location=location,
    )
    if source.kind == "raw_pdf_text" or (
        artifact["truncatedBy"] == "total_chars"
        and artifact["startLine"] == artifact["endLine"]
        and len(source.lines[artifact["startLine"] - 1]) > MAX_READ_FILE_TOTAL_CHARS
    ):
        return result, artifact

    markdown = source.markdown
    if markdown is None:
        raise RuntimeError("OCR read source is missing canonical Markdown.")
    if source.ocr_revision is None:
        raise RuntimeError("OCR read source is missing revision provenance.")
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
        "snippet": markdown[window_start:window_end],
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
