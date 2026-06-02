from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.chat.agent.context_rendering import (
    render_project_document_added_context,
    render_project_document_changed_context,
    render_reading_position_context as render_page_reading_position_context,
)
from app.chat.agent.types import (
    ChatMessageMetadata,
    CurrentPdfPageContext,
    MentionedStatementContext,
    ProjectDocumentContextEvent,
    SelectionInput,
    SelectionPageInput,
)
from app.chat.enums import ChatMessageRole
from app.chat.generated_context_records import (
    ContextEvent,
    GeneratedContextRecord,
)

if TYPE_CHECKING:
    from app.chat.models import ChatMessage

CONTEXT_EVENT_ORDER: dict[str, int] = {
    "project_document_added": 0,
    "project_document_changed": 1,
    "reading_position": 2,
    "mentioned_statements": 3,
    "active_selection": 4,
}
MAX_SELECTION_DOCUMENT_TITLE_CHARS = 255
MAX_MENTION_DOCUMENT_TITLE_CHARS = 255


@dataclass(frozen=True, slots=True)
class CurrentPdfContext:
    name: str | None = None
    document_id: str | None = None
    page: CurrentPdfPageContext | None = None


@dataclass(frozen=True, slots=True)
class GeneratedContextMessageDraft:
    event: ContextEvent
    content: str
    metadata_json: ChatMessageMetadata


def build_turn_generated_context(
    *,
    human_message_id: UUID,
    selection: SelectionInput | None,
    current_pdf: CurrentPdfContext,
    include_reading_position: bool = False,
    project_documents_added: Sequence[ProjectDocumentContextEvent] = (),
    project_documents_changed: Sequence[ProjectDocumentContextEvent] = (),
    mentioned_statements: Sequence[MentionedStatementContext] = (),
) -> tuple[GeneratedContextMessageDraft, ...]:
    drafts: list[GeneratedContextMessageDraft] = []
    for event_payload in project_documents_added:
        item = event_payload["item"]
        drafts.append(
            GeneratedContextMessageDraft(
                event="project_document_added",
                content=render_project_document_added_context(item),
                metadata_json=_generated_context_metadata(
                    extra={
                        "project_document": item,
                        "project_document_snapshot": event_payload["snapshot"],
                    },
                ),
            )
        )
    for event_payload in project_documents_changed:
        item = event_payload["item"]
        drafts.append(
            GeneratedContextMessageDraft(
                event="project_document_changed",
                content=render_project_document_changed_context(item),
                metadata_json=_generated_context_metadata(
                    extra={
                        "project_document": item,
                        "project_document_snapshot": event_payload["snapshot"],
                    },
                ),
            )
        )
    if include_reading_position:
        reading_position = render_reading_position_context(current_pdf)
        if reading_position is not None:
            drafts.append(
                GeneratedContextMessageDraft(
                    event="reading_position",
                    content=reading_position,
                    metadata_json=_generated_context_metadata(
                        extra={
                            "reading_position": {
                                "current_pdf_name": current_pdf.name,
                                "document_id": current_pdf.document_id,
                            },
                            "current_pdf_page": current_pdf.page,
                        },
                    ),
                )
            )
    if selection is not None:
        drafts.append(
            GeneratedContextMessageDraft(
                event="active_selection",
                content=render_active_selection_context(selection),
                metadata_json=_generated_context_metadata(
                    extra={"selection": selection},
                ),
            )
        )
    if mentioned_statements:
        statements = list(mentioned_statements)
        drafts.append(
            GeneratedContextMessageDraft(
                event="mentioned_statements",
                content=render_mentioned_statements_context(statements),
                metadata_json=_generated_context_metadata(
                    extra={"mentioned_statements": statements},
                ),
            )
        )
    drafts.sort(key=lambda draft: CONTEXT_EVENT_ORDER.get(draft.event, 100))
    return tuple(drafts)


def build_turn_agent_messages(
    *,
    human_message_id: UUID,
    human_content: str,
    generated_context: Sequence[GeneratedContextMessageDraft],
) -> list[BaseMessage]:
    messages: list[BaseMessage] = [
        SystemMessage(content=draft.content) for draft in generated_context
    ]
    messages.append(HumanMessage(content=human_content, id=str(human_message_id)))
    return messages


def render_active_selection_context(selection: SelectionInput) -> str:
    lines = [
        "<active_selection>",
        f"Document id: {selection['document_id']}",
    ]
    document_title = _render_selection_document_title(selection.get("document_title"))
    if document_title is not None:
        lines.append(f"Document title: {document_title}")
    lines.append(f"Pages: {_format_selection_pages(selection['pages'])}")
    expansion = selection.get("selection_expansion")
    if isinstance(expansion, dict):
        expanded_names = _list_of_renderable_statement_links(
            expansion.get("expanded_statement_names")
        )
        if expanded_names:
            lines.append("Expanded statements: " + ", ".join(expanded_names))
    statements = selection.get("statements")
    if isinstance(statements, list) and statements:
        lines.append("Statements:")
        for statement in statements:
            if isinstance(statement, dict):
                lines.extend(_render_selection_statement(statement))
    lines.extend(
        [
            "Text:",
            _indent_context_block(selection["text"]),
            "</active_selection>",
        ]
    )
    return "\n".join(lines)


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
            statement.get("markdown_start_line"),
            statement.get("markdown_end_line"),
        )
        if line_range is not None:
            lines.append(f"  markdown_lines: {line_range}")
        proof_line_range = _format_line_range(
            statement.get("proof_markdown_start_line"),
            statement.get("proof_markdown_end_line"),
        )
        if proof_line_range is not None:
            lines.append(f"  proof_markdown_lines: {proof_line_range}")
        references = _list_of_renderable_statement_links(
            statement.get("reference_names")
        )
        if references:
            lines.append(
                f"  references: {escape(_format_statement_links(references), quote=True)}"
            )
        used_by = _list_of_renderable_statement_links(statement.get("used_by_names"))
        if used_by:
            lines.append(
                f"  used_by: {escape(_format_statement_links(used_by), quote=True)}"
            )
    lines.append("</mentioned_statements>")
    return "\n".join(lines)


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


def _render_selection_statement(statement: dict[str, Any]) -> list[str]:
    name = statement.get("name")
    label = str(name) if isinstance(name, str) and name else None
    coverage = statement.get("coverage")
    matched_parts = statement.get("matched_parts")
    attrs = [f"- {label}" if label else "-"]
    if isinstance(coverage, (int, float)):
        attrs.append(f"coverage {coverage:.2f}")
    if isinstance(matched_parts, list) and matched_parts:
        attrs.append("matched " + ", ".join(str(part) for part in matched_parts))

    lines = [" ".join(attrs)]
    references = _list_of_renderable_statement_links(
        statement.get("reference_names")
    ) or _list_of_renderable_statement_links(statement.get("references"))
    used_by = _list_of_renderable_statement_links(
        statement.get("used_by_names")
    ) or _list_of_renderable_statement_links(statement.get("used_by"))
    if references:
        lines.append(f"  references: {_format_statement_links(references)}")
    if used_by:
        lines.append(f"  used_by: {_format_statement_links(used_by)}")
    return lines


def _list_of_renderable_statement_links(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    rendered: list[str] = []
    for item in value:
        if isinstance(item, str) and item.strip():
            rendered.append(item.strip())
            continue
        if isinstance(item, dict):
            name = item.get("name")
            if isinstance(name, str) and name.strip():
                rendered.append(name.strip())
    return rendered


def _format_statement_links(values: list[str]) -> str:
    rendered = values[:8]
    if len(values) > len(rendered):
        rendered.append(f"... {len(values) - len(rendered)} more")
    return "; ".join(rendered)


def render_reading_position_context(
    current_pdf: CurrentPdfContext,
) -> str | None:
    return render_page_reading_position_context(
        current_pdf_name=current_pdf.name,
        current_pdf_document_id=current_pdf.document_id,
        page=current_pdf.page,
    )


def sort_chat_messages_with_context(
    messages: Sequence["ChatMessage"],
) -> list["ChatMessage"]:
    context_by_human: dict[str, list[ChatMessage]] = {}
    passthrough: list[ChatMessage] = []
    for message in messages:
        record = GeneratedContextRecord.from_message(message)
        human_message_id = record.human_message_id_str() if record else None
        if human_message_id is not None:
            context_by_human.setdefault(human_message_id, []).append(message)
        else:
            passthrough.append(message)

    for grouped_context in context_by_human.values():
        grouped_context.sort(key=_context_sort_key)

    ordered: list[ChatMessage] = []
    for message in passthrough:
        if message.role == ChatMessageRole.human:
            ordered.extend(context_by_human.pop(str(message.id), []))
        ordered.append(message)

    for orphaned_context in context_by_human.values():
        ordered.extend(orphaned_context)
    return ordered


def chat_messages_to_langchain_messages(
    messages: Sequence["ChatMessage"],
) -> list[BaseMessage]:
    # Multiple SystemMessages preserve generated context placement for turns
    # after the initial prompt has already been constructed.
    converted: list[BaseMessage] = []
    for message in sort_chat_messages_with_context(messages):
        if message.role == ChatMessageRole.context:
            converted.append(SystemMessage(content=message.content, id=str(message.id)))
        elif message.role == ChatMessageRole.human:
            converted.append(HumanMessage(content=message.content, id=str(message.id)))
        elif message.role == ChatMessageRole.ai:
            converted.append(AIMessage(content=message.content, id=str(message.id)))
    return converted


def draft_from_context_message(
    message: "ChatMessage",
) -> GeneratedContextMessageDraft | None:
    record = GeneratedContextRecord.from_message(message)
    if record is None:
        return None
    event = record.event
    if event not in CONTEXT_EVENT_ORDER:
        return None
    return GeneratedContextMessageDraft(
        event=cast(ContextEvent, event),
        content=message.content,
        metadata_json=record.to_message_metadata(),
    )


def generated_context_human_message_id(message: "ChatMessage") -> str | None:
    record = GeneratedContextRecord.from_message(message)
    return record.human_message_id_str() if record is not None else None


def is_generated_context_message(message: "ChatMessage") -> bool:
    return GeneratedContextRecord.from_message(message) is not None


def context_event(message: "ChatMessage") -> str | None:
    record = GeneratedContextRecord.from_message(message)
    return record.event if record is not None else None


def current_pdf_from_context_message(
    message: "ChatMessage",
) -> CurrentPdfContext | None:
    record = GeneratedContextRecord.from_message(message)
    if record is None:
        return None
    current_pdf = record.current_pdf()
    if current_pdf is None:
        return None
    return CurrentPdfContext(
        name=current_pdf.name,
        document_id=current_pdf.document_id,
        page=current_pdf.page,
    )


def current_pdf_page_from_context_message(
    message: "ChatMessage",
) -> CurrentPdfPageContext | None:
    record = GeneratedContextRecord.from_message(message)
    return record.current_pdf_page() if record is not None else None


def _generated_context_metadata(
    *,
    extra: dict[str, Any] | None = None,
) -> ChatMessageMetadata:
    metadata: dict[str, Any] = {}
    if extra:
        metadata.update(extra)
    return cast(ChatMessageMetadata, metadata)


def _context_sort_key(message: "ChatMessage") -> tuple[int, str]:
    record = GeneratedContextRecord.from_message(message)
    event = record.event if record is not None else None
    return (CONTEXT_EVENT_ORDER.get(event or "", 100), str(message.id))


def _format_selection_pages(pages: list[SelectionPageInput]) -> str:
    page_numbers = sorted({page["page_index"] + 1 for page in pages})
    if not page_numbers:
        return "none"
    if len(page_numbers) == 1:
        return str(page_numbers[0])
    return ", ".join(str(page_number) for page_number in page_numbers)


def _indent_context_block(text: str) -> str:
    return "\n".join(f"  {line}" if line else "  " for line in text.splitlines())


def _clean_optional_text(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


__all__ = [
    "CurrentPdfContext",
    "GeneratedContextMessageDraft",
    "build_turn_agent_messages",
    "build_turn_generated_context",
    "chat_messages_to_langchain_messages",
    "context_event",
    "current_pdf_from_context_message",
    "current_pdf_page_from_context_message",
    "draft_from_context_message",
    "generated_context_human_message_id",
    "is_generated_context_message",
    "render_active_selection_context",
    "render_mentioned_statements_context",
    "render_reading_position_context",
    "sort_chat_messages_with_context",
]
