"""Canonical eligibility policy for retrying an unanswered human message."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from app.chat.enums import ChatMessageRole
from app.chat.exceptions import InvalidChatRetryError
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository


@dataclass(frozen=True, slots=True)
class RetryEligibility:
    """Canonical target and replay point shared by snapshots and admission."""

    human_message: ChatMessage
    human_message_id: UUID
    turn_id: UUID
    is_initial_turn: bool


async def resolve_retry_eligibility(
    *,
    repository: ChatRepository,
    thread_id: UUID,
    expected_human_message_id: UUID | None = None,
) -> RetryEligibility:
    latest = await repository.get_latest_visible_message(thread_id)
    if latest is None or latest.role != ChatMessageRole.human:
        raise InvalidChatRetryError(
            "The latest message is not an unanswered user message."
        )
    human_message_id = UUID(str(latest.id))
    if (
        expected_human_message_id is not None
        and human_message_id != expected_human_message_id
    ):
        raise InvalidChatRetryError("The retry target is stale.")

    raw_turn_id = getattr(latest, "turn_id", None)
    if raw_turn_id is None:
        raise InvalidChatRetryError(
            "Cannot retry this message because its turn history is unavailable."
        )
    turn_id = UUID(str(raw_turn_id))
    preceding = await repository.get_visible_message_before(
        thread_id=thread_id,
        message=latest,
    )
    if preceding is None:
        return RetryEligibility(
            human_message=latest,
            human_message_id=human_message_id,
            turn_id=turn_id,
            is_initial_turn=True,
        )
    if preceding.role != ChatMessageRole.ai or preceding.turn_id is None:
        raise InvalidChatRetryError(
            "Cannot retry this message because canonical checkpoint ancestry is unavailable."
        )
    return RetryEligibility(
        human_message=latest,
        human_message_id=human_message_id,
        turn_id=turn_id,
        is_initial_turn=False,
    )


__all__ = ["RetryEligibility", "resolve_retry_eligibility"]
