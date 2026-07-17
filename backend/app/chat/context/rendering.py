"""Render chat context payloads into compact model-readable system text.

The output is prompt text, not an API contract, but it preserves document ids,
line windows, and statement pointers from validated context metadata.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from html import escape
from typing import Any, cast

from app.chat.context.types import CurrentPdfPageContext
from app.chat.context.model_document_status import model_document_status
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextItem,
    ProjectDocumentsContext,
)
from app.chat.context.read_file_limits import MAX_READ_FILE_LIMIT
from app.chat.context.selection_types import (
    MAX_SELECTION_PAGES_BODY_CHARS,
    MAX_SELECTION_STATEMENTS_BODY_CHARS,
    SelectionInput,
    SelectionInputs,
    SelectionPageInput,
    SelectionStatementInput,
)
from app.statement_index.types import MentionedStatementContext

MAX_SELECTION_DOCUMENT_TITLE_CHARS = 255
MAX_MENTION_DOCUMENT_TITLE_CHARS = 255
_SELECTION_AUXILIARY_TRUNCATION_MARKER = "… [truncated]"
_SELECTION_PROMPT_INDENT = "    "


class _BoundedSelectionBody:
    """Build one auxiliary body with incremental rendered-length accounting."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._parts: list[tuple[str, int]] = []
        self._length = 0
        self._truncated = False

    def append_structure(self, value: str) -> bool:
        return self._append_atomic(value)

    def append_unescaped(self, value: str) -> bool:
        for char in value:
            if not self._append_atomic(char):
                return False
        return True

    def append_escaped(self, value: str) -> bool:
        for char in value:
            if not self._append_atomic(escape(char, quote=True)):
                return False
        return True

    def append_escaped_range(self, value: str, start: int, end: int) -> bool:
        for index in range(start, end):
            if not self._append_atomic(escape(value[index], quote=True)):
                return False
        return True

    def render(self) -> str:
        return "".join(value for value, _cost in self._parts)

    def _append_atomic(self, value: str) -> bool:
        if self._truncated:
            return False
        cost = len(value)
        if self._length + cost <= self._limit:
            self._parts.append((value, cost))
            self._length += cost
            return True

        marker_cost = len(_SELECTION_AUXILIARY_TRUNCATION_MARKER)
        while self._parts and self._length + marker_cost > self._limit:
            _removed, removed_cost = self._parts.pop()
            self._length -= removed_cost
        self._parts.append((_SELECTION_AUXILIARY_TRUNCATION_MARKER, marker_cost))
        self._length += marker_cost
        self._truncated = True
        return False


def render_project_documents_context(
    context: ProjectDocumentsContext | None,
) -> str | None:
    if context is None:
        return None

    truncated = "true" if context["truncated"] else "false"
    lines = [
        (
            f'<project_documents count="{context["total_count"]}" '
            f'rendered="{context["rendered_count"]}" '
            f'truncated="{truncated}">'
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


def render_project_documents_added_context(
    items: Sequence[ProjectDocumentContextItem],
) -> str:
    lines = [
        "<project_document_added>",
        "Documents added since this chat context baseline:",
    ]
    lines.extend(_render_project_document_event_item(item) for item in items)
    lines.append("</project_document_added>")
    return "\n".join(lines)


def render_project_documents_changed_context(
    items: Sequence[ProjectDocumentContextItem],
) -> str:
    lines = [
        "<project_document_changed>",
        "Documents changed since this chat context baseline:",
    ]
    lines.extend(_render_project_document_event_item(item) for item in items)
    lines.append("</project_document_changed>")
    return "\n".join(lines)


def _render_project_document_event_item(item: ProjectDocumentContextItem) -> str:
    return (
        f'- title="{_xml_attr(item["title"])}" '
        f'document_id="{_xml_attr(item["id"])}" '
        f'status="{_xml_attr(_model_status_for_context_item(item))}"'
    )


def render_active_selections_context(selections: SelectionInputs) -> str:
    """Render one ordered collection without exposing debug-only fields."""

    lines = [f'<active_selections count="{len(selections)}">']
    for index, selection in enumerate(selections):
        lines.append(f'  <selection index="{index}">')
        for rendered_line in _render_selection_lines(selection):
            lines.extend(
                f"{_SELECTION_PROMPT_INDENT}{line}"
                for line in rendered_line.splitlines()
            )
        lines.append("  </selection>")
    lines.append("</active_selections>")
    return "\n".join(lines)


def _render_selection_lines(selection: SelectionInput) -> list[str]:
    lines = [f"Document id: {selection['document_id']}"]
    document_title = _render_selection_document_title(selection.get("document_title"))
    if document_title is not None:
        lines.append(f"Document title: {document_title}")
    lines.append(_render_selection_pages_block(selection["pages"]))
    statements_block = _render_selection_statements_block(selection)
    if statements_block is not None:
        lines.append(statements_block)
    lines.extend(
        [
            "Text:",
            _indent_context_block(selection["text"]),
        ]
    )
    return lines


def render_mentioned_statements_context(
    statements: Sequence[MentionedStatementContext],
) -> str:
    first = statements[0]
    lines = [
        (
            f'<mentioned_statements document_id="{escape(first["document_id"], quote=True)}" '
            f'document_title="{_render_mention_document_title(first["document_title"])}">'
        ),
        "Statements explicitly mentioned by the user:",
    ]
    for statement in statements:
        lines.append(f"- {escape(statement['name'], quote=True)}")
        line_range = _format_line_range(
            statement["markdown_start_line"],
            statement["markdown_end_line"],
        )
        if line_range is not None:
            lines.append(f"  markdown_lines: {line_range}")
        proof_line_range = _format_line_range(
            statement["proof_markdown_start_line"],
            statement["proof_markdown_end_line"],
        )
        if proof_line_range is not None:
            lines.append(f"  proof_markdown_lines: {proof_line_range}")
        references = _list_of_renderable_statement_links(statement["reference_names"])
        if references:
            lines.append(
                f"  references: {escape(_format_statement_links(references), quote=True)}"
            )
        used_by = _list_of_renderable_statement_links(statement["used_by_names"])
        if used_by:
            lines.append(
                f"  used_by: {escape(_format_statement_links(used_by), quote=True)}"
            )
    lines.append("</mentioned_statements>")
    return "\n".join(lines)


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

    start_line = page.get("markdown_start_line")
    end_line = page.get("markdown_end_line")
    if isinstance(start_line, int) and isinstance(end_line, int):
        confidence = page.get("confidence") or "unknown"
        line_window = f"{start_line}-{end_line} ({confidence})"
    else:
        line_window = "unavailable"
    lines = [
        f"<{tag}>",
        f"Current open PDF: {_clean_text(current_pdf_name) or 'unknown'}",
        f"{label}: {page['page_number']}",
        f"Document id: {page['document_id']}",
        f"OCR markdown line window for this page: {line_window}",
    ]
    if isinstance(start_line, int) and isinstance(end_line, int):
        limit = min(max(end_line - start_line + 1, 1), MAX_READ_FILE_LIMIT)
        # read_file offsets are one-indexed markdown lines; current-page
        # summaries are already in that domain.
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


def _render_mention_document_title(value: object) -> str:
    if not isinstance(value, str):
        return ""
    title = " ".join(value.split())
    return escape(title[:MAX_MENTION_DOCUMENT_TITLE_CHARS], quote=True)


def _format_line_range(start: object, end: object) -> str | None:
    if isinstance(start, int) and isinstance(end, int):
        return f"{start}-{end}"
    if isinstance(start, int):
        return str(start)
    if isinstance(end, int):
        return str(end)
    return None


def _render_selection_document_title(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    title = " ".join(value.split())
    if not title:
        return None
    return escape(title[:MAX_SELECTION_DOCUMENT_TITLE_CHARS], quote=True)


def _render_selection_pages_block(pages: list[SelectionPageInput]) -> str:
    body = _BoundedSelectionBody(MAX_SELECTION_PAGES_BODY_CHARS)
    page_numbers: set[int] = set()
    unbounded_length = 0
    for page in pages:
        page_number = page["page_index"] + 1
        if page_number in page_numbers:
            continue
        if page_numbers:
            unbounded_length += len(", ")
        unbounded_length += len(str(page_number))
        page_numbers.add(page_number)
        if unbounded_length > MAX_SELECTION_PAGES_BODY_CHARS:
            break
    if not page_numbers:
        body.append_structure("none")
        return f"Pages: {body.render()}"
    for index, page_number in enumerate(sorted(page_numbers)):
        if index > 0 and not body.append_structure(", "):
            break
        if not body.append_unescaped(str(page_number)):
            break
    return f"Pages: {body.render()}"


def _render_selection_statements_block(selection: SelectionInput) -> str | None:
    statements = selection.get("statements")
    expansion = selection.get("selection_expansion")
    if not statements or expansion is None:
        return None
    accepted_indices = expansion["expanded_statement_indices"]
    if not accepted_indices:
        return None

    accepted = _accepted_selection_statements(
        statements,
        accepted_indices,
    )
    body = _BoundedSelectionBody(MAX_SELECTION_STATEMENTS_BODY_CHARS)
    seen_names: set[str] = set()
    seen_name_lengths: set[int] = set()
    rendered_any = False
    for statement in accepted:
        name = statement["name"]
        if not name:
            continue
        name_length = len(name)
        if name_length in seen_name_lengths and name in seen_names:
            continue
        bullet = "\n- " if rendered_any else "- "
        rendered_any = True
        if not body.append_structure(bullet) or not body.append_escaped(name):
            break
        seen_names.add(name)
        seen_name_lengths.add(name_length)
        if not _append_selection_relationships(body, statement):
            break
    return f"Statements:\n{body.render()}" if rendered_any else None


def _accepted_selection_statements(
    statements: list[SelectionStatementInput],
    accepted_indices: list[int],
) -> Iterator[SelectionStatementInput]:
    """Yield the resolver-accepted subsequence without rescoring coverage."""

    accepted = iter(accepted_indices)
    accepted_index = next(accepted, None)
    seen_indices: set[int] = set()
    for statement in statements:
        while accepted_index in seen_indices:
            accepted_index = next(accepted, None)
        if accepted_index is None:
            return
        statement_index = statement["statement_index"]
        if statement_index != accepted_index:
            continue
        seen_indices.add(statement_index)
        yield statement
        accepted_index = next(accepted, None)


def _append_selection_relationships(
    body: _BoundedSelectionBody,
    statement: SelectionStatementInput,
) -> bool:
    for field_name, label in (
        ("reference_names", "references"),
        ("used_by_names", "used_by"),
    ):
        names = statement.get(field_name)
        if not names:
            continue
        seen: set[str] = set()
        seen_lengths: set[int] = set()
        rendered_any = False
        for name in names:
            bounds = _stripped_string_bounds(name)
            if bounds is None:
                continue
            start, end = bounds
            normalized_length = end - start
            normalized: str | None = None
            if normalized_length in seen_lengths:
                normalized = name[start:end]
                if normalized in seen:
                    continue
            if not rendered_any:
                if not body.append_structure(f"\n  {label}: "):
                    return False
                rendered_any = True
            elif not body.append_structure("; "):
                return False
            if not body.append_escaped_range(name, start, end):
                return False
            if normalized is None:
                seen.add(name[start:end])
            else:
                seen.add(normalized)
            seen_lengths.add(normalized_length)
    return True


def _stripped_string_bounds(value: str) -> tuple[int, int] | None:
    start = 0
    end = len(value)
    while start < end and value[start].isspace():
        start += 1
    if start == end:
        return None
    while end > start and value[end - 1].isspace():
        end -= 1
    return start, end


def _list_of_renderable_statement_links(value: list[str] | None) -> list[str]:
    if value is None:
        return []
    rendered: list[str] = []
    for item in value:
        if item.strip():
            rendered.append(item.strip())
    return rendered


def _format_statement_links(values: list[str]) -> str:
    rendered = values[:8]
    if len(values) > len(rendered):
        rendered.append(f"... {len(values) - len(rendered)} more")
    return "; ".join(rendered)


def _indent_context_block(text: str) -> str:
    return "\n".join(f"  {line}" if line else "  " for line in text.splitlines())
