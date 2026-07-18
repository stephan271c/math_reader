"""Registry for generated chat-context event types.

Definitions centralize the stable event name, persisted metadata parser, and
draft builder. Their order is the model-context order used for new turns and
for replaying persisted generated context next to the human message.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeGuard
from uuid import UUID

from app.chat.context.events.active_selections import (
    active_selections_draft,
    parse_active_selections_generated_context_record,
)
from app.chat.context.events.mentioned_statements import (
    mentioned_statements_draft,
    parse_mentioned_statements_generated_context_record,
)
from app.chat.context.events.project_documents import (
    parse_project_document_added_generated_context_record,
    parse_project_document_changed_generated_context_record,
    project_document_added_draft,
    project_document_changed_draft,
)
from app.chat.context.events.reading_position import (
    parse_reading_position_generated_context_record,
    reading_position_draft,
)
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.parse_errors import GeneratedContextMetadataParseError
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
)
from app.chat.context.selection_types import ChatSelectionSnapshot
from app.statement_index.types import MentionedStatementContext

if TYPE_CHECKING:
    from app.chat.context.generated_records import GeneratedContextRecord


@dataclass(frozen=True, slots=True)
class GeneratedContextBuildInputs:
    """Per-turn facts that may produce generated context rows."""

    selections: Sequence[ChatSelectionSnapshot]
    current_pdf: CurrentPdfContext
    include_reading_position: bool = False
    project_documents_added: Sequence[ProjectDocumentContextEvent] = ()
    project_documents_changed: Sequence[ProjectDocumentContextEvent] = ()
    mentioned_statements: Sequence[MentionedStatementContext] = ()


@dataclass(frozen=True, slots=True)
class GeneratedContextEventDefinition:
    """Registry entry for one stable generated-context event contract."""

    event: ContextEvent
    order: int
    record_parser: Callable[[UUID, object], "GeneratedContextRecord"]
    build_draft: Callable[
        [GeneratedContextBuildInputs],
        GeneratedContextMessageDraft | None,
    ]


_DEFINITIONS: dict[ContextEvent, GeneratedContextEventDefinition] = {
    "project_document_added": GeneratedContextEventDefinition(
        event="project_document_added",
        order=0,
        record_parser=parse_project_document_added_generated_context_record,
        build_draft=lambda inputs: project_document_added_draft(
            inputs.project_documents_added
        ),
    ),
    "project_document_changed": GeneratedContextEventDefinition(
        event="project_document_changed",
        order=1,
        record_parser=parse_project_document_changed_generated_context_record,
        build_draft=lambda inputs: project_document_changed_draft(
            inputs.project_documents_changed
        ),
    ),
    "reading_position": GeneratedContextEventDefinition(
        event="reading_position",
        order=2,
        record_parser=parse_reading_position_generated_context_record,
        build_draft=lambda inputs: reading_position_draft(
            inputs.current_pdf,
            include=inputs.include_reading_position,
        ),
    ),
    "mentioned_statements": GeneratedContextEventDefinition(
        event="mentioned_statements",
        order=3,
        record_parser=parse_mentioned_statements_generated_context_record,
        build_draft=lambda inputs: mentioned_statements_draft(
            inputs.mentioned_statements
        ),
    ),
    "active_selections": GeneratedContextEventDefinition(
        event="active_selections",
        order=4,
        record_parser=parse_active_selections_generated_context_record,
        build_draft=lambda inputs: active_selections_draft(inputs.selections),
    ),
}


def generated_context_event_definitions() -> tuple[
    GeneratedContextEventDefinition, ...
]:
    """Return event definitions in the order they are shown to the model."""

    return tuple(sorted(_DEFINITIONS.values(), key=lambda definition: definition.order))


def is_context_event(value: object) -> TypeGuard[ContextEvent]:
    """Narrow a stored event string to the generated-context event set."""

    return isinstance(value, str) and value in _DEFINITIONS


def generated_context_event_definition(
    event: str | None,
) -> GeneratedContextEventDefinition | None:
    """Look up the registry entry for a stored event name."""

    if not is_context_event(event):
        return None
    return _DEFINITIONS[event]


def context_event_order(event: str | None) -> int:
    """Return the sort position used when generated rows are replayed."""

    definition = generated_context_event_definition(event)
    return definition.order if definition is not None else 100


def build_generated_context_drafts(
    inputs: GeneratedContextBuildInputs,
) -> tuple[GeneratedContextMessageDraft, ...]:
    """Build the generated context messages that precede a human turn."""

    drafts: list[GeneratedContextMessageDraft] = []
    for definition in generated_context_event_definitions():
        draft = definition.build_draft(inputs)
        if draft is None:
            continue
        if draft.event != definition.event:
            raise RuntimeError(
                f"Generated context draft for {definition.event!r} returned "
                f"{draft.event!r}."
            )
        drafts.append(draft)
    return tuple(drafts)


def parse_generated_context_record(
    event: str | None,
    human_message_id: UUID,
    payload: object,
) -> "GeneratedContextRecord":
    """Validate one persisted generated-context row through its event parser."""

    definition = generated_context_event_definition(event)
    if definition is None:
        raise GeneratedContextMetadataParseError(
            f"unknown generated context event {event!r}"
        )
    return definition.record_parser(human_message_id, payload)
