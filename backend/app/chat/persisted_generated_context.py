from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.chat.context_types import CurrentPdfPageContext
from app.chat.enums import ChatMessageRole
from app.chat.generated_context import (
    CONTEXT_EVENT_ORDER,
    CurrentPdfContext,
    GeneratedContextMessageDraft,
)
from app.chat.generated_context_records import ContextEvent, GeneratedContextRecord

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
        grouped_context.sort(key=persisted_generated_context_sort_key)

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
    # Multiple SystemMessages preserve generated context placement for turns
    # after the initial prompt has already been constructed.
    converted: list[BaseMessage] = []
    for message in sort_persisted_chat_messages_with_generated_context(messages):
        if message.role == ChatMessageRole.context:
            converted.append(SystemMessage(content=message.content, id=str(message.id)))
        elif message.role == ChatMessageRole.human:
            converted.append(HumanMessage(content=message.content, id=str(message.id)))
        elif message.role == ChatMessageRole.ai:
            converted.append(AIMessage(content=message.content, id=str(message.id)))
    return converted


def draft_from_persisted_context_message(
    message: "ChatMessage",
) -> GeneratedContextMessageDraft | None:
    record = GeneratedContextRecord.from_message(message)
    if record is None:
        return None
    event = record.event
    if event not in CONTEXT_EVENT_ORDER:
        return None
    return GeneratedContextMessageDraft(
        event=cast(ContextEvent, event),
        content=message.content,
        metadata_json=record.to_message_metadata(),
    )


def generated_context_human_message_id(message: "ChatMessage") -> str | None:
    record = GeneratedContextRecord.from_message(message)
    return record.human_message_id_str() if record is not None else None


def is_generated_context_message(message: "ChatMessage") -> bool:
    return GeneratedContextRecord.from_message(message) is not None


def context_event(message: "ChatMessage") -> str | None:
    record = GeneratedContextRecord.from_message(message)
    return record.event if record is not None else None


def current_pdf_from_context_message(
    message: "ChatMessage",
) -> CurrentPdfContext | None:
    record = GeneratedContextRecord.from_message(message)
    if record is None:
        return None
    current_pdf = record.current_pdf()
    if current_pdf is None:
        return None
    return CurrentPdfContext(
        name=current_pdf.name,
        document_id=current_pdf.document_id,
        page=current_pdf.page,
    )


def current_pdf_page_from_context_message(
    message: "ChatMessage",
) -> CurrentPdfPageContext | None:
    record = GeneratedContextRecord.from_message(message)
    return record.current_pdf_page() if record is not None else None


def persisted_generated_context_sort_key(message: "ChatMessage") -> tuple[int, str]:
    record = GeneratedContextRecord.from_message(message)
    event = record.event if record is not None else None
    return (CONTEXT_EVENT_ORDER.get(event or "", 100), str(message.id))
