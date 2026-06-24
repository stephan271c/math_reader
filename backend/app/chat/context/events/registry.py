from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeGuard
from uuid import UUID

from app.chat.context.events.active_selection import (
    active_selection_draft,
    parse_active_selection_generated_context_record,
    parse_active_selection_context_metadata,
)
from app.chat.context.events.mentioned_statements import (
    mentioned_statements_draft,
    parse_mentioned_statements_generated_context_record,
    parse_mentioned_statements_context_metadata,
)
from app.chat.context.events.project_documents import (
    parse_project_document_added_generated_context_record,
    parse_project_document_changed_generated_context_record,
    parse_project_document_events_context_metadata,
    project_document_added_draft,
    project_document_changed_draft,
)
from app.chat.context.events.reading_position import (
    parse_reading_position_generated_context_record,
    parse_reading_position_context_metadata,
    reading_position_draft,
    render_reading_position_context as _render_reading_position_context,
)
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.generated_metadata import GeneratedContextMetadata
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.parse_errors import GeneratedContextMetadataParseError
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
)
from app.chat.context.selection_types import SelectionInput
from app.statement_index.types import MentionedStatementContext

if TYPE_CHECKING:
    from app.chat.context.generated_records import GeneratedContextRecord


@dataclass(frozen=True, slots=True)
class GeneratedContextBuildInputs:
    selection: SelectionInput | None
    current_pdf: CurrentPdfContext
    include_reading_position: bool = False
    project_documents_added: Sequence[ProjectDocumentContextEvent] = ()
    project_documents_changed: Sequence[ProjectDocumentContextEvent] = ()
    mentioned_statements: Sequence[MentionedStatementContext] = ()


@dataclass(frozen=True, slots=True)
class GeneratedContextEventDefinition:
    event: ContextEvent
    order: int
    parse_metadata: Callable[[object], GeneratedContextMetadata]
    record_parser: Callable[[UUID, object], "GeneratedContextRecord"]
    build_draft: Callable[
        [GeneratedContextBuildInputs],
        GeneratedContextMessageDraft | None,
    ]

    def parse_record(
        self,
        human_message_id: UUID,
        payload: object,
    ) -> "GeneratedContextRecord":
        return self.record_parser(human_message_id, payload)


_DEFINITIONS: dict[ContextEvent, GeneratedContextEventDefinition] = {
    "project_document_added": GeneratedContextEventDefinition(
        event="project_document_added",
        order=0,
        parse_metadata=parse_project_document_events_context_metadata,
        record_parser=parse_project_document_added_generated_context_record,
        build_draft=lambda inputs: project_document_added_draft(
            inputs.project_documents_added
        ),
    ),
    "project_document_changed": GeneratedContextEventDefinition(
        event="project_document_changed",
        order=1,
        parse_metadata=parse_project_document_events_context_metadata,
        record_parser=parse_project_document_changed_generated_context_record,
        build_draft=lambda inputs: project_document_changed_draft(
            inputs.project_documents_changed
        ),
    ),
    "reading_position": GeneratedContextEventDefinition(
        event="reading_position",
        order=2,
        parse_metadata=parse_reading_position_context_metadata,
        record_parser=parse_reading_position_generated_context_record,
        build_draft=lambda inputs: reading_position_draft(
            inputs.current_pdf,
            include=inputs.include_reading_position,
        ),
    ),
    "mentioned_statements": GeneratedContextEventDefinition(
        event="mentioned_statements",
        order=3,
        parse_metadata=parse_mentioned_statements_context_metadata,
        record_parser=parse_mentioned_statements_generated_context_record,
        build_draft=lambda inputs: mentioned_statements_draft(
            inputs.mentioned_statements
        ),
    ),
    "active_selection": GeneratedContextEventDefinition(
        event="active_selection",
        order=4,
        parse_metadata=parse_active_selection_context_metadata,
        record_parser=parse_active_selection_generated_context_record,
        build_draft=lambda inputs: active_selection_draft(inputs.selection),
    ),
}


def generated_context_event_definitions() -> tuple[
    GeneratedContextEventDefinition, ...
]:
    return tuple(sorted(_DEFINITIONS.values(), key=lambda definition: definition.order))


def is_context_event(value: object) -> TypeGuard[ContextEvent]:
    return isinstance(value, str) and value in _DEFINITIONS


def generated_context_event_definition(
    event: str | None,
) -> GeneratedContextEventDefinition | None:
    if not is_context_event(event):
        return None
    return _DEFINITIONS[event]


def context_event_order(event: str | None) -> int:
    definition = generated_context_event_definition(event)
    return definition.order if definition is not None else 100


def build_generated_context_drafts(
    inputs: GeneratedContextBuildInputs,
) -> tuple[GeneratedContextMessageDraft, ...]:
    drafts = [
        draft
        for definition in generated_context_event_definitions()
        if (draft := definition.build_draft(inputs)) is not None
    ]
    return tuple(sorted(drafts, key=lambda draft: context_event_order(draft.event)))


def render_reading_position_context(
    current_pdf: CurrentPdfContext,
) -> str | None:
    return _render_reading_position_context(current_pdf)


def parse_generated_context_metadata(
    event: str | None,
    payload: object,
) -> GeneratedContextMetadata:
    definition = generated_context_event_definition(event)
    if definition is None:
        raise GeneratedContextMetadataParseError(
            f"unknown generated context event {event!r}"
        )
    return definition.parse_metadata(payload)


def parse_generated_context_record(
    event: str | None,
    human_message_id: UUID,
    payload: object,
) -> "GeneratedContextRecord":
    definition = generated_context_event_definition(event)
    if definition is None:
        raise GeneratedContextMetadataParseError(
            f"unknown generated context event {event!r}"
        )
    return definition.parse_record(human_message_id, payload)
