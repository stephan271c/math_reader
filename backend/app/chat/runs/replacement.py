from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.message_metadata_types import ChatMessageMetadata
from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository


@dataclass(slots=True)
class ChatMessageUpdatePlan:
    message_id: UUID
    content: str
    metadata_json: ChatMessageMetadata | None
    turn_id: UUID


@dataclass(slots=True)
class ChatReplacementPlan:
    expected_tail_message_ids: tuple[UUID, ...]
    human_message_id: UUID
    turn_id: UUID
    delete_message_ids: tuple[UUID, ...] = ()
    update_human_message: ChatMessageUpdatePlan | None = None
    generated_context_drafts: tuple[GeneratedContextMessageDraft, ...] = ()


async def apply_replacement_plan(
    *,
    repository: ChatRepository,
    thread_id: UUID,
    replacement_plan: ChatReplacementPlan | None,
) -> None:
    if replacement_plan is None:
        return

    actual_tail = await repository.list_visible_tail_message_ids(
        thread_id=thread_id,
        limit=len(replacement_plan.expected_tail_message_ids),
    )
    _ensure_replacement_tail(
        actual_tail=actual_tail,
        replacement_plan=replacement_plan,
    )
    await repository.replace_context_messages_for_human(
        thread_id=thread_id,
        human_message_id=replacement_plan.human_message_id,
        turn_id=replacement_plan.turn_id,
        generated_context_drafts=replacement_plan.generated_context_drafts,
    )

    if replacement_plan.update_human_message is not None:
        update_plan = replacement_plan.update_human_message
        message = await repository.get_message(
            thread_id=thread_id,
            message_id=update_plan.message_id,
        )
        if message is None:
            raise RuntimeError(
                f"Cannot apply chat edit; message {update_plan.message_id} not found."
            )
        await repository.update_message(
            message,
            content=update_plan.content,
            metadata_json=update_plan.metadata_json,
            turn_id=update_plan.turn_id,
        )
    else:
        human_message = await repository.get_message_by_role(
            thread_id=thread_id,
            message_id=replacement_plan.human_message_id,
            role=ChatMessageRole.human,
        )
        if human_message is None:
            raise RuntimeError(
                "Cannot apply chat replacement; human message "
                f"{replacement_plan.human_message_id} not found."
            )
        if getattr(human_message, "turn_id", None) is None:
            await repository.assign_message_turn_id(
                human_message,
                turn_id=replacement_plan.turn_id,
            )

    delete_messages = await repository.list_messages_by_ids(
        thread_id=thread_id,
        message_ids=replacement_plan.delete_message_ids,
    )
    if delete_messages:
        await repository.delete_messages(delete_messages)


def _ensure_replacement_tail(
    *,
    actual_tail: tuple[UUID, ...],
    replacement_plan: ChatReplacementPlan,
) -> None:
    expected = replacement_plan.expected_tail_message_ids
    if actual_tail != expected:
        raise RuntimeError(
            "Cannot apply chat replacement; thread messages changed while the "
            "replacement response was streaming."
        )
