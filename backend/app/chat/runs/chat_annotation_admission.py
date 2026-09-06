"""Authorize new annotation snapshots against the thread's latest response."""

from collections.abc import Sequence
from uuid import UUID

from app.chat.context.chat_annotation_types import ChatAnnotation
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatAnnotationContextInvalidError
from app.chat.message_parts import StoredTextPart, message_parts_from_storage
from app.chat.models import ChatMessage


def admit_chat_annotations(
    *,
    requests: Sequence[ChatAnnotation],
    thread_id: UUID,
    latest_message: ChatMessage | None,
) -> tuple[ChatAnnotation, ...]:
    if not requests:
        return ()
    if (
        latest_message is None
        or latest_message.thread_id != thread_id
        or latest_message.role != ChatMessageRole.ai
    ):
        raise ChatAnnotationContextInvalidError()
    parts = message_parts_from_storage(
        latest_message.parts_json, message_id=latest_message.id
    ).parts
    for request in requests:
        if (
            request.source_message_id != latest_message.id
            or request.locator.body_index >= len(parts)
        ):
            raise ChatAnnotationContextInvalidError()
        part = parts[request.locator.body_index]
        if not isinstance(part, StoredTextPart) or not part.text.strip():
            raise ChatAnnotationContextInvalidError()
    # The selected quote is user-supplied context. Authorization proves source
    # identity and supported body, never promotes its contents to instructions.
    return tuple(requests)
