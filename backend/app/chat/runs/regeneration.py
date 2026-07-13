"""Canonical eligibility policy for regenerating the latest human turn."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from app.chat.enums import ChatMessageRole
from app.chat.exceptions import InvalidChatRegenerationError
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository


@dataclass(frozen=True, slots=True)
class RegenerationTarget:
    """Public optimistic guard for the latest replayable human turn."""

    human_message_id: UUID
    expected_assistant_message_id: UUID | None


@dataclass(frozen=True, slots=True)
class EligibleRegeneration:
    """A canonically proven regeneration target."""

    target: RegenerationTarget


@dataclass(frozen=True, slots=True)
class IneligibleRegeneration:
    """Canonical transcript state proves regeneration is not available."""


@dataclass(frozen=True, slots=True)
class UnavailableRegeneration:
    """Regeneration truth could not be established at this snapshot boundary."""


type RegenerationAvailability = (
    EligibleRegeneration | IneligibleRegeneration | UnavailableRegeneration
)


@dataclass(frozen=True, slots=True)
class RegenerationEligibility:
    """Canonical target and replay facts shared by snapshots and admission."""

    human_message: ChatMessage
    assistant_message: ChatMessage | None
    preceding_message: ChatMessage | None
    target: RegenerationTarget
    turn_id: UUID
    is_initial_turn: bool


async def resolve_regeneration_eligibility(
    *,
    repository: ChatRepository,
    thread_id: UUID,
) -> RegenerationEligibility:
    """Resolve the latest canonical human turn and its optional answer."""

    latest = await repository.get_latest_visible_message(thread_id)
    if latest is None:
        raise InvalidChatRegenerationError("The thread has no turn to regenerate.")

    if latest.role == ChatMessageRole.human:
        human_message = latest
        assistant_message = None
    elif latest.role == ChatMessageRole.ai:
        assistant_message = latest
        human_message = await repository.get_human_message_before(
            thread_id=thread_id,
            message=assistant_message,
        )
        if human_message is None:
            raise InvalidChatRegenerationError(
                "The latest assistant has no canonical user turn."
            )
    else:
        raise InvalidChatRegenerationError(
            "The latest message is not a regeneratable turn."
        )

    latest_human = await repository.get_latest_human_message(thread_id)
    human_message_id = UUID(str(human_message.id))
    if latest_human is None or UUID(str(latest_human.id)) != human_message_id:
        raise InvalidChatRegenerationError(
            "Only the latest user turn can be regenerated."
        )

    raw_turn_id = getattr(human_message, "turn_id", None)
    if raw_turn_id is None:
        raise InvalidChatRegenerationError(
            "Cannot regenerate this message because its turn history is unavailable."
        )
    turn_id = UUID(str(raw_turn_id))
    if assistant_message is not None:
        assistant_turn_id = getattr(assistant_message, "turn_id", None)
        if assistant_turn_id is None or UUID(str(assistant_turn_id)) != turn_id:
            raise InvalidChatRegenerationError(
                "The latest assistant does not answer the target user turn."
            )

    preceding_message = await repository.get_visible_message_before(
        thread_id=thread_id,
        message=human_message,
    )
    if preceding_message is not None and (
        preceding_message.role != ChatMessageRole.ai
        or preceding_message.turn_id is None
    ):
        raise InvalidChatRegenerationError(
            "Cannot regenerate this message because canonical ancestry is unavailable."
        )

    return RegenerationEligibility(
        human_message=human_message,
        assistant_message=assistant_message,
        preceding_message=preceding_message,
        target=RegenerationTarget(
            human_message_id=human_message_id,
            expected_assistant_message_id=(
                None if assistant_message is None else UUID(str(assistant_message.id))
            ),
        ),
        turn_id=turn_id,
        is_initial_turn=preceding_message is None,
    )


async def require_regeneration_eligibility(
    *,
    repository: ChatRepository,
    thread_id: UUID,
    human_message_id: UUID,
    expected_assistant_message_id: UUID | None,
) -> RegenerationEligibility:
    """Validate an optimistic regeneration command against canonical state."""

    eligibility = await resolve_regeneration_eligibility(
        repository=repository,
        thread_id=thread_id,
    )
    if eligibility.target.human_message_id != human_message_id:
        raise InvalidChatRegenerationError("The regeneration user target is stale.")
    if (
        eligibility.target.expected_assistant_message_id
        != expected_assistant_message_id
    ):
        raise InvalidChatRegenerationError(
            "The regeneration answer state or assistant target is stale."
        )
    return eligibility


__all__ = [
    "EligibleRegeneration",
    "IneligibleRegeneration",
    "RegenerationAvailability",
    "RegenerationEligibility",
    "RegenerationTarget",
    "UnavailableRegeneration",
    "require_regeneration_eligibility",
    "resolve_regeneration_eligibility",
]
