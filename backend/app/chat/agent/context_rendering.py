from __future__ import annotations

from html import escape
from typing import Any, cast

from app.chat.agent.model_document_status import model_document_status
from app.chat.agent.types import (
    CurrentPdfPageContext,
    ProjectDocumentContextItem,
    ProjectDocumentsContext,
)
from app.chat.agent.tool.read_file import MAX_READ_FILE_LIMIT
from app.projects.repository import ProjectDocumentSnapshot

MAX_PROJECT_DOCUMENT_ENTRIES = 500
MAX_PROJECT_DOCUMENT_CONTEXT_CHARS = 4000


def build_project_documents_context(
    *,
    documents: list[ProjectDocumentSnapshot],
    current_document_id: str | None,
) -> ProjectDocumentsContext:
    items = [
        build_project_document_context_item(
            document, current_document_id=current_document_id
        )
        for document in _ordered_documents(
            documents,
            current_document_id=current_document_id,
        )
    ]

    rendered_items: list[ProjectDocumentContextItem] = []
    truncated = len(items) > MAX_PROJECT_DOCUMENT_ENTRIES
    for item in items[:MAX_PROJECT_DOCUMENT_ENTRIES]:
        candidate = {
            "total_count": len(items),
            "rendered_count": len(rendered_items) + 1,
            "truncated": truncated or len(rendered_items) + 1 < len(items),
            "items": [*rendered_items, item],
        }
        rendered = render_project_documents_context(candidate)
        if (
            rendered is not None
            and len(rendered) > MAX_PROJECT_DOCUMENT_CONTEXT_CHARS
            and rendered_items
        ):
            truncated = True
            break
        rendered_items.append(item)

    return {
        "total_count": len(items),
        "rendered_count": len(rendered_items),
        "truncated": truncated or len(rendered_items) < len(items),
        "items": rendered_items,
    }


def render_project_documents_context(
    context: ProjectDocumentsContext | None,
) -> str | None:
    if context is None:
        return None

    lines = [
        (
            f'<project_documents count="{context["total_count"]}" '
            f'rendered="{context["rendered_count"]}" '
            f'truncated="{_xml_bool(context["truncated"])}">'
        ),
        (
            "Each entry is a project PDF available to the tools. Use document_id "
            "with retrieve_project_context(scope='document') or "
            "read_file(document_id=...)."
        ),
    ]
    for index, item in enumerate(context["items"], start=1):
        attrs = [
            f'title="{_xml_attr(item["title"])}"',
            f'document_id="{_xml_attr(item["id"])}"',
            f'status="{_xml_attr(_model_status_for_context_item(item))}"',
        ]
        if item["is_current"]:
            attrs.append('current="true"')
        lines.append(f"{index}. {' '.join(attrs)}")
    if context["truncated"]:
        omitted = max(context["total_count"] - context["rendered_count"], 0)
        lines.append(
            f"... {omitted} more documents omitted. Use list_project_documents "
            "for the complete list."
        )
    lines.append("</project_documents>")
    return "\n".join(lines)


def render_initial_reading_position_context(
    *,
    current_pdf_name: str | None,
    current_pdf_document_id: str | None = None,
    page: CurrentPdfPageContext | None = None,
) -> str | None:
    return _render_current_pdf_context(
        tag="initial_reading_position",
        current_pdf_name=current_pdf_name,
        current_pdf_document_id=current_pdf_document_id,
        page=page,
        label="Initial visible page",
    )


def render_reading_position_context(
    *,
    current_pdf_name: str | None,
    current_pdf_document_id: str | None = None,
    page: CurrentPdfPageContext | None = None,
) -> str | None:
    return _render_current_pdf_context(
        tag="reading_position",
        current_pdf_name=current_pdf_name,
        current_pdf_document_id=current_pdf_document_id,
        page=page,
        label="Current visible page",
    )


def render_project_document_added_context(item: ProjectDocumentContextItem) -> str:
    return "\n".join(
        [
            "<project_document_added>",
            (
                f'title="{_xml_attr(item["title"])}" '
                f'document_id="{_xml_attr(item["id"])}" '
                f'status="{_xml_attr(_model_status_for_context_item(item))}"'
            ),
            "</project_document_added>",
        ]
    )


def render_project_document_changed_context(item: ProjectDocumentContextItem) -> str:
    return "\n".join(
        [
            "<project_document_changed>",
            (
                f'title="{_xml_attr(item["title"])}" '
                f'document_id="{_xml_attr(item["id"])}" '
                f'status="{_xml_attr(_model_status_for_context_item(item))}"'
            ),
            "</project_document_changed>",
        ]
    )


def _render_current_pdf_context(
    *,
    tag: str,
    current_pdf_name: str | None,
    current_pdf_document_id: str | None,
    page: CurrentPdfPageContext | None,
    label: str,
) -> str | None:
    document_id = page["document_id"] if page is not None else current_pdf_document_id
    if page is None and not document_id:
        return None
    if page is None:
        lines = [
            f"<{tag}>",
            f"Current open PDF: {_clean_text(current_pdf_name) or 'unknown'}",
            f"Document id: {document_id}",
            (
                "Use retrieve_project_context(scope='current_pdf') or read_file "
                "to inspect this PDF before answering document-specific questions."
            ),
        ]
        lines.append(f"</{tag}>")
        return "\n".join(lines)

    line_window = _line_window_text(page)
    lines = [
        f"<{tag}>",
        f"Current open PDF: {_clean_text(current_pdf_name) or 'unknown'}",
        f"{label}: {page['page_number']}",
        f"Document id: {page['document_id']}",
        f"OCR markdown line window for this page: {line_window}",
    ]
    start_line = page.get("markdown_start_line")
    end_line = page.get("markdown_end_line")
    if isinstance(start_line, int) and isinstance(end_line, int):
        limit = min(max(end_line - start_line + 1, 1), MAX_READ_FILE_LIMIT)
        lines.append(
            f'Use read_file(document_id="{page["document_id"]}", '
            f"offset={start_line}, limit={limit}) to inspect the page text "
            "before answering page-specific questions."
        )
    else:
        lines.append(
            "Use retrieve_project_context(scope='current_pdf') or read_file with "
            "a nearby known offset if needed."
        )
    lines.append(f"</{tag}>")
    return "\n".join(lines)


def _line_window_text(page: CurrentPdfPageContext) -> str:
    start_line = page.get("markdown_start_line")
    end_line = page.get("markdown_end_line")
    if isinstance(start_line, int) and isinstance(end_line, int):
        confidence = page.get("confidence") or "unknown"
        return f"{start_line}-{end_line} ({confidence})"
    return "unavailable"


def _xml_bool(value: bool) -> str:
    return "true" if value else "false"


def _xml_attr(value: str) -> str:
    return escape(value, quote=True)


def _clean_text(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _model_status_for_context_item(item: ProjectDocumentContextItem) -> str:
    raw_item = cast(dict[str, Any], item)
    raw_status = raw_item.get("status")
    return model_document_status(
        raw_status if isinstance(raw_status, str) else None,
    )


def build_project_document_context_item(
    document: ProjectDocumentSnapshot,
    *,
    current_document_id: str | None,
) -> ProjectDocumentContextItem:
    return {
        "id": document.id,
        "title": document.title,
        "status": model_document_status(
            document.status,
            has_ocr_markdown=bool(document.ocr_markdown_sha256),
        ),
        "is_current": bool(current_document_id and document.id == current_document_id),
    }


def _ordered_documents(
    documents: list[ProjectDocumentSnapshot],
    *,
    current_document_id: str | None,
) -> list[ProjectDocumentSnapshot]:
    # Keep repository order within priority groups so existing project ordering
    # remains stable while making the initial current/OCR-ready docs prominent.
    indexed = list(enumerate(documents))
    indexed.sort(
        key=lambda item: (
            0 if current_document_id and item[1].id == current_document_id else 1,
            0 if item[1].has_ocr else 1,
            item[0],
        )
    )
    return [document for _, document in indexed]


__all__ = [
    "MAX_PROJECT_DOCUMENT_CONTEXT_CHARS",
    "MAX_PROJECT_DOCUMENT_ENTRIES",
    "build_project_document_context_item",
    "build_project_documents_context",
    "render_initial_reading_position_context",
    "render_project_document_added_context",
    "render_project_document_changed_context",
    "render_project_documents_context",
    "render_reading_position_context",
]
