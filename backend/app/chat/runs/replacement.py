"""Typed plans for replacing chat messages after replay streaming."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias
from uuid import UUID

from app.chat.context.selection_types import ChatSelection
from app.chat.context.chat_annotation_types import TextAnnotation
from app.chat.repository import ChatRepository


@dataclass(frozen=True, slots=True)
class ChatMessageUpdatePlan:
    """User-owned product content replaced by an Edit."""

    content: str
    selections: tuple[ChatSelection, ...]
    chat_annotations: tuple[TextAnnotation, ...] = ()


@dataclass(frozen=True, slots=True)
class AnsweredRegenerationReplacementPlan:
    """Settlement guard for atomically replacing one canonical assistant."""

    human_message_id: UUID
    turn_id: UUID
    expected_assistant_message_id: UUID


@dataclass(frozen=True, slots=True)
class UnansweredRegenerationReplacementPlan:
    """Settlement guard for appending the first canonical assistant."""

    human_message_id: UUID
    turn_id: UUID


@dataclass(frozen=True, slots=True)
class EditReplacementPlan:
    """Settlement facts for changing the latest eligible human message."""

    human_message_id: UUID
    turn_id: UUID
    delete_message_ids: tuple[UUID, ...]
    human_message_update: ChatMessageUpdatePlan


RegenerationReplacementPlan: TypeAlias = (
    AnsweredRegenerationReplacementPlan | UnansweredRegenerationReplacementPlan
)
ChatReplacementPlan: TypeAlias = RegenerationReplacementPlan | EditReplacementPlan


async def apply_replacement_plan(
    *,
    repository: ChatRepository,
    thread_id: UUID,
    replacement_plan: ChatReplacementPlan | None,
) -> None:
    """Apply a trusted replacement plan inside the assistant transaction."""

    if replacement_plan is None:
        return

    if isinstance(replacement_plan, EditReplacementPlan):
        loaded_messages = await repository.list_messages_by_ids(
            thread_id=thread_id,
            message_ids=(
                replacement_plan.human_message_id,
                *replacement_plan.delete_message_ids,
            ),
        )
        message = loaded_messages[0]
        delete_messages = loaded_messages[1:]
        message = await repository.update_human_message_for_edit(
            message,
            content=replacement_plan.human_message_update.content,
            selections=replacement_plan.human_message_update.selections,
            chat_annotations=replacement_plan.human_message_update.chat_annotations,
            turn_id=replacement_plan.turn_id,
        )
    elif isinstance(replacement_plan, AnsweredRegenerationReplacementPlan):
        delete_messages = await repository.list_messages_by_ids(
            thread_id=thread_id,
            message_ids=(replacement_plan.expected_assistant_message_id,),
        )
    elif isinstance(replacement_plan, UnansweredRegenerationReplacementPlan):
        delete_messages = []
    else:
        raise TypeError("Unsupported chat replacement plan.")

    if delete_messages:
        await repository.delete_messages(delete_messages)
