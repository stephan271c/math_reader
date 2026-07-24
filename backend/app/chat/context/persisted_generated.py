"""Prepare persisted chat messages with generated context for model replay.

Generated context rows are stored separately from human rows but rendered before
their owning human message, then merged into one SystemMessage for LangChain.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.chat.enums import ChatMessageRole
from app.chat.context.events.registry import context_event_order, is_context_event
from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.generated_records import GeneratedContextInvariantError

if TYPE_CHECKING:
    from app.chat.models import ChatMessage


@dataclass(frozen=True, slots=True)
class _GeneratedContextMessage:
    message: ChatMessage
    event: ContextEvent
    human_message_id: UUID


if TYPE_CHECKING:
    _PersistedChatMessageEntry = ChatMessage | _GeneratedContextMessage
else:
    _PersistedChatMessageEntry = object


def sort_persisted_chat_messages_with_generated_context(
    messages: Sequence["ChatMessage"],
) -> list["ChatMessage"]:
    """Return storage rows in the same order used for replay and display."""
    return [
        entry.message if isinstance(entry, _GeneratedContextMessage) else entry
        for entry in _sorted_persisted_chat_message_entries(messages)
    ]


def _sorted_persisted_chat_message_entries(
    messages: Sequence["ChatMessage"],
) -> list[_PersistedChatMessageEntry]:
    context_by_human: dict[str, list[_GeneratedContextMessage]] = {}
    passthrough: list[ChatMessage] = []
    for message in messages:
        generated = _project_generated_context_message(message)
        if generated is not None:
            context_by_human.setdefault(str(generated.human_message_id), []).append(
                generated
            )
        else:
            passthrough.append(message)

    for grouped_context in context_by_human.values():
        grouped_context.sort(
            key=lambda entry: (
                context_event_order(entry.event),
                str(entry.message.id),
            )
        )

    ordered: list[_PersistedChatMessageEntry] = []
    for message in passthrough:
        if message.role == ChatMessageRole.human:
            ordered.extend(context_by_human.pop(str(message.id), []))
        ordered.append(message)

    # Rows without their owning human message are still persisted data; keep
    # them after normal history rather than dropping context during replay.
    for orphaned_context in context_by_human.values():
        ordered.extend(orphaned_context)
    return ordered


def _project_generated_context_message(
    message: ChatMessage,
) -> _GeneratedContextMessage | None:
    """Order canonical sidecars from projected columns, not nested metadata."""

    if getattr(message, "is_generated_context", False) is not True:
        return None
    if message.role != ChatMessageRole.context:
        raise GeneratedContextInvariantError(
            f"Malformed generated context message {message.id}: "
            "generated context rows must use context role."
        )
    if not is_context_event(message.context_event):
        raise GeneratedContextInvariantError(
            f"Malformed generated context message {message.id}: "
            f"unknown generated context event {message.context_event!r}."
        )
    if message.context_human_message_id is None:
        raise GeneratedContextInvariantError(
            f"Malformed generated context message {message.id}: "
            "generated context human message id is missing."
        )
    return _GeneratedContextMessage(
        message=message,
        event=message.context_event,
        human_message_id=message.context_human_message_id,
    )


def persisted_chat_messages_to_langchain_messages(
    messages: Sequence["ChatMessage"],
) -> list[BaseMessage]:
    """Convert DB rows into LangChain messages, coalescing same-turn context."""
    converted: list[BaseMessage] = []
    generated_context_buffer: list[ChatMessage] = []
    for entry in _sorted_persisted_chat_message_entries(messages):
        if isinstance(entry, _GeneratedContextMessage):
            generated_context_buffer.append(entry.message)
            continue
        message = entry
        _append_generated_context_message(converted, generated_context_buffer)
        generated_context_buffer = []
        if message.role == ChatMessageRole.context:
            converted.append(SystemMessage(content=message.content, id=str(message.id)))
        elif message.role == ChatMessageRole.human:
            converted.append(HumanMessage(content=message.content, id=str(message.id)))
        elif message.role == ChatMessageRole.ai:
            converted.append(AIMessage(content=message.content, id=str(message.id)))
    _append_generated_context_message(converted, generated_context_buffer)
    return converted


def _append_generated_context_message(
    converted: list[BaseMessage],
    context_messages: Sequence["ChatMessage"],
) -> None:
    if not context_messages:
        return
    content = "\n\n".join(message.content for message in context_messages)
    if len(context_messages) == 1:
        converted.append(SystemMessage(content=content, id=str(context_messages[0].id)))
        return
    converted.append(SystemMessage(content=content))
