"""Prepare persisted visible chat messages for model replay."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.chat.enums import ChatMessageRole
from app.chat.context.turn_context_snapshot import (
    TurnContextSnapshotDecodeError,
    frozen_model_context_from_metadata,
)

if TYPE_CHECKING:
    from app.chat.models import ChatMessage


def persisted_chat_messages_to_langchain_messages(
    messages: Sequence["ChatMessage"],
) -> list[BaseMessage]:
    """Convert visible rows using each human-owned exact frozen context block."""

    converted: list[BaseMessage] = []
    for message in messages:
        if message.role == ChatMessageRole.human:
            try:
                frozen_context = frozen_model_context_from_metadata(
                    message.turn_context_json
                )
            except TurnContextSnapshotDecodeError as exc:
                raise TurnContextSnapshotDecodeError(
                    f"Human message {message.id} has invalid frozen model context: {exc}"
                ) from exc
            if frozen_context:
                converted.append(SystemMessage(content=frozen_context))
            converted.append(HumanMessage(content=message.content, id=str(message.id)))
        elif message.role == ChatMessageRole.ai:
            converted.append(AIMessage(content=message.content, id=str(message.id)))
    return converted
