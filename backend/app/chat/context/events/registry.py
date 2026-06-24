from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeGuard

from app.chat.context.events.active_selection import (
    coerce_active_selection_context_metadata,
    active_selection_draft,
    parse_active_selection_context_metadata,
)
from app.chat.context.events.mentioned_statements import (
    coerce_mentioned_statements_context_metadata,
    mentioned_statements_draft,
    parse_mentioned_statements_context_metadata,
)
from app.chat.context.events.project_documents import (
    coerce_project_document_events_context_metadata,
    parse_project_document_events_context_metadata,
    project_document_added_draft,
    project_document_changed_draft,
)
from app.chat.context.events.reading_position import (
    coerce_reading_position_context_metadata,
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
    coerce_metadata: Callable[[object], GeneratedContextMetadata | None]
    parse_metadata: Callable[[object], GeneratedContextMetadata]
    build_draft: Callable[
        [GeneratedContextBuildInputs],
        GeneratedContextMessageDraft | None,
    ]


_DEFINITIONS: dict[ContextEvent, GeneratedContextEventDefinition] = {
    "project_document_added": GeneratedContextEventDefinition(
        event="project_document_added",
        order=0,
        coerce_metadata=coerce_project_document_events_context_metadata,
        parse_metadata=parse_project_document_events_context_metadata,
        build_draft=lambda inputs: project_document_added_draft(
            inputs.project_documents_added
        ),
    ),
    "project_document_changed": GeneratedContextEventDefinition(
        event="project_document_changed",
        order=1,
        coerce_metadata=coerce_project_document_events_context_metadata,
        parse_metadata=parse_project_document_events_context_metadata,
        build_draft=lambda inputs: project_document_changed_draft(
            inputs.project_documents_changed
        ),
    ),
    "reading_position": GeneratedContextEventDefinition(
        event="reading_position",
        order=2,
        coerce_metadata=coerce_reading_position_context_metadata,
        parse_metadata=parse_reading_position_context_metadata,
        build_draft=lambda inputs: reading_position_draft(
            inputs.current_pdf,
            include=inputs.include_reading_position,
        ),
    ),
    "mentioned_statements": GeneratedContextEventDefinition(
        event="mentioned_statements",
        order=3,
        coerce_metadata=coerce_mentioned_statements_context_metadata,
        parse_metadata=parse_mentioned_statements_context_metadata,
        build_draft=lambda inputs: mentioned_statements_draft(
            inputs.mentioned_statements
        ),
    ),
    "active_selection": GeneratedContextEventDefinition(
        event="active_selection",
        order=4,
        coerce_metadata=coerce_active_selection_context_metadata,
        parse_metadata=parse_active_selection_context_metadata,
        build_draft=lambda inputs: active_selection_draft(inputs.selection),
    ),
}

_CANONICAL_METADATA_KEYS: dict[ContextEvent, frozenset[str]] = {
    "project_document_added": frozenset(("project_document_events",)),
    "project_document_changed": frozenset(("project_document_events",)),
    "reading_position": frozenset(("reading_position", "current_pdf_page")),
    "mentioned_statements": frozenset(("mentioned_statements",)),
    "active_selection": frozenset(("selection",)),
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


def coerce_generated_context_metadata(
    event: str | None,
    payload: object,
) -> GeneratedContextMetadata | None:
    definition = generated_context_event_definition(event)
    if definition is None:
        return None
    if not _has_canonical_metadata_keys(definition.event, payload):
        return None
    return definition.coerce_metadata(payload)


def parse_generated_context_metadata(
    event: str | None,
    payload: object,
) -> GeneratedContextMetadata:
    definition = generated_context_event_definition(event)
    if definition is None:
        raise GeneratedContextMetadataParseError(
            f"unknown generated context event {event!r}"
        )
    if not _has_canonical_metadata_keys(definition.event, payload):
        raise GeneratedContextMetadataParseError(
            "generated context metadata has invalid keys for event "
            f"{definition.event!r}"
        )
    return definition.parse_metadata(payload)


def _has_canonical_metadata_keys(event: ContextEvent, payload: object) -> bool:
    if not isinstance(payload, Mapping):
        return False
    return frozenset(payload) == _CANONICAL_METADATA_KEYS[event]
