"""Read bounded OCR markdown windows for PDF chat tools.

The model sees one-indexed line labels and pages through source lines with
next_offset. Long source lines may be split for display without changing the
source-line pagination contract.
"""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.artifacts import (
    retrieval_citation_refs,
    retrieval_source_artifact,
)
from app.chat.agent.tool.document_access import require_project_document
from app.chat.agent.tool.types import ReadFileResult, RetrievalSourceArtifact
from app.chat.context.read_file_limits import (
    DEFAULT_READ_FILE_LIMIT,
    MAX_READ_FILE_LIMIT,
)
from app.documents.repositories.documents import DocumentsRepository
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.rag.models import DocumentChunk
from app.rag.retrieval_results import retrieval_result_from_persisted_chunk

MAX_READ_FILE_LINE_CHARS = 5000
MAX_READ_FILE_TOTAL_CHARS = 50_000
MAX_READ_FILE_SOURCE_COUNT = 20
MAX_READ_FILE_SOURCE_ARTIFACT_BYTES = 32 * 1024


async def read_file_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    project_id: UUID,
    document_id: str,
    offset: int = 1,
    limit: int = DEFAULT_READ_FILE_LIMIT,
) -> ReadFileResult:
    """Return a project-authorized OCR markdown slice with bounded text size."""

    if offset < 1:
        raise ValueError("Markdown read offset must be greater than or equal to 1.")
    if limit < 1:
        raise ValueError("Markdown read limit must be greater than or equal to 1.")

    effective_limit = min(limit, MAX_READ_FILE_LIMIT)
    async with session_factory() as session:
        requested_document_id = await require_project_document(
            session,
            project_id=project_id,
            document_id=document_id,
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
            # Return one shortened line when needed so callers can still
            # advance with next_offset instead of retrying the same window.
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


async def read_file_with_sources_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    project_id: UUID,
    document_id: str,
    offset: int = 1,
    limit: int = DEFAULT_READ_FILE_LIMIT,
) -> tuple[ReadFileResult, RetrievalSourceArtifact]:
    """Read OCR markdown and expose overlapping indexed chunks as citations."""

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=document_id,
        offset=offset,
        limit=limit,
    )
    resolved_document_id = UUID(result["document_id"])
    async with session_factory() as session:
        chunks = list(
            (
                await session.scalars(
                    select(DocumentChunk)
                    .join(Document, Document.id == DocumentChunk.document_id)
                    .where(
                        DocumentChunk.document_id == resolved_document_id,
                        Document.status == DocumentStatus.indexed,
                        DocumentChunk.markdown_start_line <= result["end_line"],
                        DocumentChunk.markdown_end_line >= result["start_line"],
                    )
                    .order_by(
                        DocumentChunk.markdown_start_line,
                        DocumentChunk.chunk_id,
                    )
                    .limit(MAX_READ_FILE_SOURCE_COUNT)
                )
            ).all()
        )

    retrieval_results = [
        retrieval_result_from_persisted_chunk(chunk, score=0.0) for chunk in chunks
    ]
    citation_refs = retrieval_citation_refs(retrieval_results)
    return result, retrieval_source_artifact(
        retrieval_results,
        document_titles={resolved_document_id: result["title"]},
        citation_refs=citation_refs,
        max_sources=MAX_READ_FILE_SOURCE_COUNT,
        max_serialized_bytes=MAX_READ_FILE_SOURCE_ARTIFACT_BYTES,
    )


def _format_file_read_lines(line_number: int, line: str) -> list[str]:
    """Prefix OCR lines with stable one-indexed labels for model use."""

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
