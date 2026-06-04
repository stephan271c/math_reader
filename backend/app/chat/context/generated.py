from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated_metadata import (
    GeneratedContextMetadata,
    active_selection_context_metadata,
    generated_context_metadata_from_persisted,
    mentioned_statements_context_metadata,
    project_document_events_context_metadata,
    reading_position_context_metadata,
)
from app.chat.context.generated_context_events import (
    CONTEXT_EVENT_ORDER,
    ContextEvent,
)
from app.chat.context.rendering import (
    render_active_selection_context,
    render_mentioned_statements_context,
    render_project_documents_added_context,
    render_project_documents_changed_context,
    render_reading_position_context as render_page_reading_position_context,
)
from app.chat.context.generated_records import GeneratedContextRecord
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.selection_types import SelectionInput
from app.statement_index.types import MentionedStatementContext

if TYPE_CHECKING:
    from app.chat.models import ChatMessage


@dataclass(frozen=True, slots=True)
class GeneratedContextMessageDraft:
    event: ContextEvent
    content: str
    metadata_json: GeneratedContextMetadata


def build_turn_generated_context(
    *,
    selection: SelectionInput | None,
    current_pdf: CurrentPdfContext,
    include_reading_position: bool = False,
    project_documents_added: Sequence[ProjectDocumentContextEvent] = (),
    project_documents_changed: Sequence[ProjectDocumentContextEvent] = (),
    mentioned_statements: Sequence[MentionedStatementContext] = (),
) -> tuple[GeneratedContextMessageDraft, ...]:
    drafts: list[GeneratedContextMessageDraft] = []
    if project_documents_added:
        added_items = [event.item for event in project_documents_added]
        drafts.append(
            GeneratedContextMessageDraft(
                event="project_document_added",
                content=render_project_documents_added_context(added_items),
                metadata_json=project_document_events_context_metadata(
                    project_documents_added
                ),
            )
        )
    if project_documents_changed:
        changed_items = [event.item for event in project_documents_changed]
        drafts.append(
            GeneratedContextMessageDraft(
                event="project_document_changed",
                content=render_project_documents_changed_context(changed_items),
                metadata_json=project_document_events_context_metadata(
                    project_documents_changed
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
                    metadata_json=reading_position_context_metadata(
                        current_pdf_name=current_pdf.name,
                        document_id=current_pdf.document_id,
                        page=current_pdf.page,
                    ),
                )
            )
    if selection is not None:
        drafts.append(
            GeneratedContextMessageDraft(
                event="active_selection",
                content=render_active_selection_context(selection),
                metadata_json=active_selection_context_metadata(selection),
            )
        )
    if mentioned_statements:
        statements = list(mentioned_statements)
        drafts.append(
            GeneratedContextMessageDraft(
                event="mentioned_statements",
                content=render_mentioned_statements_context(statements),
                metadata_json=mentioned_statements_context_metadata(statements),
            )
        )
    drafts.sort(key=lambda draft: CONTEXT_EVENT_ORDER.get(draft.event, 100))
    return tuple(drafts)


def render_reading_position_context(
    current_pdf: CurrentPdfContext,
) -> str | None:
    return render_page_reading_position_context(
        current_pdf_name=current_pdf.name,
        current_pdf_document_id=current_pdf.document_id,
        page=current_pdf.page,
    )


def draft_from_persisted_context_message(
    message: "ChatMessage",
) -> GeneratedContextMessageDraft | None:
    record = GeneratedContextRecord.from_message(message)
    if record is None:
        return None
    event = record.event
    if event not in CONTEXT_EVENT_ORDER:
        return None
    metadata = generated_context_metadata_from_persisted(
        cast(ContextEvent, event),
        record.payload,
    )
    if metadata is None:
        return None
    return GeneratedContextMessageDraft(
        event=cast(ContextEvent, event),
        content=message.content,
        metadata_json=metadata,
    )
