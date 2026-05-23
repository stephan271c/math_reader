from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.alignment.service import AlignmentIndexService
from app.chat.agent.types import CurrentPdfPageContext
from app.chat.schemas import CurrentPdfPageInput
from app.documents.repository import DocumentsRepository
from app.projects.repository import ProjectsRepository

PageConfidence = Literal["high", "medium", "unavailable"]


async def resolve_current_page_context(
    *,
    session: AsyncSession,
    project_id: UUID,
    page: CurrentPdfPageInput | None,
) -> CurrentPdfPageContext | None:
    if page is None:
        return None

    documents = await ProjectsRepository(session).list_documents(project_id)
    document = next(
        (item for item in documents if UUID(str(item.id)) == page.document_id),
        None,
    )
    if document is None:
        raise ValueError(
            "Current PDF page document is not linked to the thread project."
        )

    base: CurrentPdfPageContext = {
        "document_id": str(page.document_id),
        "page_index": page.page_index,
        "page_number": page.page_number,
        "markdown_start_line": None,
        "markdown_end_line": None,
        "mapping_method": None,
        "confidence": "unavailable",
    }

    markdown = document.artifact.ocr_markdown if document.artifact else None
    if not markdown:
        return base

    full_document = await DocumentsRepository(session).get(document.id)
    if full_document is None:
        return base

    summary = await AlignmentIndexService().get_current_page_summary(
        document=full_document,
        page_index=page.page_index,
        session=session,
    )
    if summary is not None:
        return {
            **base,
            "markdown_start_line": summary["markdown_start_line"],
            "markdown_end_line": summary["markdown_end_line"],
            "mapping_method": "selection_alignment",
            "confidence": summary["confidence"],
        }

    alignment = await AlignmentIndexService().get_current_index(
        document=full_document,
        session=session,
        commit_on_rebuild=False,
    )
    if not isinstance(alignment, dict):
        return base

    window = page_markdown_window_from_alignment(
        markdown=markdown,
        alignment=alignment,
        page_index=page.page_index,
    )
    if window is None:
        return base

    return {
        **base,
        "markdown_start_line": window["markdown_start_line"],
        "markdown_end_line": window["markdown_end_line"],
        "mapping_method": "selection_alignment",
        "confidence": window["confidence"],
    }


def page_markdown_window_from_alignment(
    *,
    markdown: str,
    alignment: dict[str, Any],
    page_index: int,
) -> dict[str, int | PageConfidence] | None:
    lines = alignment.get("lines")
    if not isinstance(lines, list):
        return None

    page_lines = [
        line
        for line in lines
        if isinstance(line, dict) and line.get("page_index") == page_index
    ]
    if not page_lines:
        return None

    starts: list[int] = []
    ends: list[int] = []
    mapped_line_count = 0
    for line in page_lines:
        fragments = line.get("markdown_fragments")
        if not isinstance(fragments, list):
            continue
        line_had_mapping = False
        for fragment in fragments:
            if not isinstance(fragment, dict):
                continue
            offsets = fragment.get("markdown_offsets")
            if not isinstance(offsets, dict):
                continue
            start = offsets.get("start")
            end = offsets.get("end")
            if isinstance(start, int) and isinstance(end, int) and end >= start:
                starts.append(start)
                ends.append(end)
                line_had_mapping = True
        if line_had_mapping:
            mapped_line_count += 1

    if not starts or not ends:
        return None

    confidence: PageConfidence = (
        "high"
        if mapped_line_count >= 5 or mapped_line_count / max(len(page_lines), 1) >= 0.5
        else "medium"
    )
    return {
        "markdown_start_line": markdown_line_number_for_char_offset(
            markdown,
            min(starts),
            is_end_offset=False,
        ),
        "markdown_end_line": markdown_line_number_for_char_offset(
            markdown,
            max(ends),
            is_end_offset=True,
        ),
        "confidence": confidence,
    }


def markdown_line_number_for_char_offset(
    markdown: str,
    offset: int,
    *,
    is_end_offset: bool = False,
) -> int:
    if not markdown:
        return 1

    clamped = max(0, min(offset, len(markdown)))
    if is_end_offset and clamped > 0:
        clamped -= 1
        while clamped > 0 and markdown[clamped] == "\n":
            clamped -= 1
    return markdown.count("\n", 0, clamped) + 1


def current_page_context_key(
    page: CurrentPdfPageContext | None,
) -> tuple[str | None, int | None, int | None, int | None, str | None]:
    if page is None:
        return (None, None, None, None, None)
    return (
        page.get("document_id"),
        page.get("page_index"),
        page.get("markdown_start_line"),
        page.get("markdown_end_line"),
        page.get("mapping_method"),
    )


__all__ = [
    "current_page_context_key",
    "markdown_line_number_for_char_offset",
    "page_markdown_window_from_alignment",
    "resolve_current_page_context",
]
