from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID

from app.chat.context_types import CurrentPdfPageContext
from app.chat.context_rendering import (
    render_active_selection_context,
    render_mentioned_statements_context,
    render_project_document_added_context,
    render_project_document_changed_context,
    render_reading_position_context as render_page_reading_position_context,
)
from app.chat.generated_context_records import ContextEvent
from app.chat.message_metadata_types import ChatMessageMetadata
from app.chat.project_document_context_types import ProjectDocumentContextEvent
from app.chat.selection_types import SelectionInput
from app.statement_index.types import MentionedStatementContext

CONTEXT_EVENT_ORDER: dict[str, int] = {
    "project_document_added": 0,
    "project_document_changed": 1,
    "reading_position": 2,
    "mentioned_statements": 3,
    "active_selection": 4,
}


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
    _ = human_message_id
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


def render_reading_position_context(
    current_pdf: CurrentPdfContext,
) -> str | None:
    return render_page_reading_position_context(
        current_pdf_name=current_pdf.name,
        current_pdf_document_id=current_pdf.document_id,
        page=current_pdf.page,
    )


def _generated_context_metadata(
    *,
    extra: dict[str, Any] | None = None,
) -> ChatMessageMetadata:
    metadata: dict[str, Any] = {}
    if extra:
        metadata.update(extra)
    return cast(ChatMessageMetadata, metadata)
