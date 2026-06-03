from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.chat.enums import ChatMessageRole
from app.chat.generated_context_records import (
    GeneratedContextRecord,
    generated_context_record_sort_key,
    is_generated_context_message,
)

if TYPE_CHECKING:
    from app.chat.models import ChatMessage


def sort_persisted_chat_messages_with_generated_context(
    messages: Sequence["ChatMessage"],
) -> list["ChatMessage"]:
    context_by_human: dict[str, list[ChatMessage]] = {}
    passthrough: list[ChatMessage] = []
    for message in messages:
        record = GeneratedContextRecord.from_message(message)
        human_message_id = record.human_message_id_str() if record else None
        if human_message_id is not None:
            context_by_human.setdefault(human_message_id, []).append(message)
        else:
            passthrough.append(message)

    for grouped_context in context_by_human.values():
        grouped_context.sort(key=generated_context_record_sort_key)

    ordered: list[ChatMessage] = []
    for message in passthrough:
        if message.role == ChatMessageRole.human:
            ordered.extend(context_by_human.pop(str(message.id), []))
        ordered.append(message)

    for orphaned_context in context_by_human.values():
        ordered.extend(orphaned_context)
    return ordered


def persisted_chat_messages_to_langchain_messages(
    messages: Sequence["ChatMessage"],
) -> list[BaseMessage]:
    converted: list[BaseMessage] = []
    generated_context_buffer: list[ChatMessage] = []
    for message in sort_persisted_chat_messages_with_generated_context(messages):
        if is_generated_context_message(message):
            generated_context_buffer.append(message)
            continue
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
