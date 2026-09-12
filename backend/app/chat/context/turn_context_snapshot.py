"""Ephemeral model-visible turn-context rendering."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.mentioned_statements_context import MentionedStatementsContext
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.rendering import (
    render_active_selections_context,
    render_chat_annotations_context,
    render_project_documents_added_context,
    render_project_documents_changed_context,
    render_reading_position_context,
)
from app.chat.context.selection_types import ChatSelection
from app.chat.context.chat_annotation_types import TextAnnotation


@dataclass(frozen=True, slots=True)
class TurnContextMessage:
    content: str


@dataclass(frozen=True, slots=True)
class TurnContextBuildInputs:
    selections: Sequence[ChatSelection]
    current_pdf: CurrentPdfContext
    chat_annotations: Sequence[TextAnnotation] = ()
    include_reading_position: bool = False
    project_documents_added: Sequence[ProjectDocumentContextEvent] = ()
    project_documents_changed: Sequence[ProjectDocumentContextEvent] = ()
    mentioned_statements: MentionedStatementsContext | None = None


def build_turn_context_messages(
    inputs: TurnContextBuildInputs,
) -> tuple[TurnContextMessage, ...]:
    contents: list[str] = []
    if inputs.project_documents_added:
        contents.append(
            render_project_documents_added_context(inputs.project_documents_added)
        )
    if inputs.project_documents_changed:
        contents.append(
            render_project_documents_changed_context(inputs.project_documents_changed)
        )
    if inputs.include_reading_position:
        reading_position = render_reading_position_context(inputs.current_pdf)
        if reading_position is None:
            raise ValueError("included reading position must be renderable")
        contents.append(reading_position)
    if inputs.mentioned_statements is not None:
        contents.append(inputs.mentioned_statements.render())
    if inputs.selections:
        contents.append(render_active_selections_context(inputs.selections))
    if inputs.chat_annotations:
        contents.append(render_chat_annotations_context(inputs.chat_annotations))
    return tuple(TurnContextMessage(content=content) for content in contents)


__all__ = [
    "TurnContextBuildInputs",
    "TurnContextMessage",
    "build_turn_context_messages",
]
