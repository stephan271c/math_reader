"""Resolve explicit PDF locations against the document's current line space."""

from __future__ import annotations

import re
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.errors import ModelToolInputError, ModelToolUnavailableError
from app.chat.agent.tool.read_file_source import ReadFileSource
from app.chat.read_file_location import DocumentHeadingLocation, PdfPageLocation
from app.documents.alignment.reader import (
    AlignmentIndexReader,
    AlignmentUnavailableError,
)
from app.documents.alignment.sources import AlignmentSourceOcrNotReadyError
from app.documents.repositories.artifacts import (
    DocumentPdfLineIndexStaleError,
    DocumentPdfLineIndexUnavailableError,
)
from app.documents.repositories.documents import DocumentsRepository
from doc_processing.markdown.structure import parse_markdown_sections


async def resolve_document_location(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    document_id: UUID,
    source: ReadFileSource,
    location: PdfPageLocation | DocumentHeadingLocation,
) -> int:
    """Return a one-based source line, refusing missing or ambiguous mappings."""

    if isinstance(location, DocumentHeadingLocation):
        if source.markdown is None:
            raise ModelToolUnavailableError(
                "Chapter and section headings are unavailable for this document's text."
            )
        requested = " ".join(location.heading.casefold().split())
        if not requested:
            raise ModelToolInputError("A chapter or section heading must not be blank.")
        requested_number = requested.removeprefix(location.kind + " ")
        matches = []
        for section in parse_markdown_sections(source.markdown):
            if section.heading_start is None:
                continue
            heading = " ".join(section.heading.casefold().split())
            numbered = re.match(
                r"^(?:(chapter|section)\s+)?(\d+(?:\.\d+)*|[ivxlcdm]+)(?=[\s.:—–-]|$)",
                heading,
            )
            if heading == requested or (
                numbered is not None
                and numbered[2] == requested_number
                and (
                    numbered[1] == location.kind
                    or numbered[1] is None
                    and (location.kind == "section" or section.level == 1)
                )
            ):
                matches.append(section)
        if len(matches) != 1:
            reason = "ambiguous" if matches else "unavailable"
            raise ModelToolUnavailableError(
                f"Requested {location.kind} {location.heading!r} is {reason} in the document headings. Use an exact unique heading or search_project to find the passage."
            )
        heading_start = matches[0].heading_start
        assert heading_start is not None
        return source.markdown.count("\n", 0, heading_start) + 1

    page_index = location.page - 1
    if source.kind == "raw_pdf_text":
        pdf_index = source.pdf_line_index
        if pdf_index is None:
            raise RuntimeError("Raw PDF source is missing its page index.")
        if page_index not in {page.page_index for page in pdf_index.pages}:
            raise ModelToolInputError(
                f"PDF page {location.page} is outside this document's {len(pdf_index.pages)} pages."
            )
        for line_number, line in enumerate(
            (
                line
                for line in sorted(
                    pdf_index.lines, key=lambda item: item.global_line_index
                )
                if line.text
            ),
            1,
        ):
            if line.page_index == page_index:
                return line_number
        raise ModelToolUnavailableError(
            f"PDF page {location.page} has no readable text."
        )

    async with session_factory() as session:
        try:
            alignment_source = await DocumentsRepository(
                session
            ).get_alignment_read_source(document_id)
        except (
            AlignmentSourceOcrNotReadyError,
            DocumentPdfLineIndexStaleError,
            DocumentPdfLineIndexUnavailableError,
        ) as exc:
            raise ModelToolUnavailableError(
                f"PDF page {location.page} has no available Markdown mapping."
            ) from exc
        if (
            alignment_source is None
            or alignment_source.ocr_revision != source.ocr_revision
        ):
            raise ModelToolUnavailableError(
                f"PDF page {location.page} has no current Markdown mapping."
            )
        if page_index not in {
            page.page_index for page in alignment_source.pdf_line_index.pages
        }:
            raise ModelToolInputError(
                f"PDF page {location.page} is outside this document's {len(alignment_source.pdf_line_index.pages)} pages."
            )
        try:
            alignment_index = (
                await AlignmentIndexReader().require_current_alignment_index(
                    source=alignment_source,
                    page_indices={page_index},
                    session=session,
                )
            )
        except AlignmentUnavailableError as exc:
            raise ModelToolUnavailableError(
                f"PDF page {location.page} has no current Markdown mapping."
            ) from exc
    if not alignment_index.mappings:
        raise ModelToolUnavailableError(
            f"PDF page {location.page} has no mapped readable text."
        )
    if source.markdown is None:
        raise RuntimeError("OCR source is missing canonical Markdown.")
    return (
        source.markdown.count(
            "\n", 0, min(mapping.markdown_start for mapping in alignment_index.mappings)
        )
        + 1
    )
