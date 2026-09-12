"""Authorize quotations against the latest response or a project-owned artifact."""

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.chat_annotation_types import (
    ArtifactAnnotation,
    ChatAnnotation,
    TextAnnotation,
)
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatAnnotationContextInvalidError
from app.chat.message_parts import StoredTextPart, message_parts_from_storage
from app.chat.models import ChatMessage
from app.projects.models import ProjectMarkdownArtifact


async def admit_text_annotations(
    *,
    requests: Sequence[TextAnnotation],
    session: AsyncSession,
    project_id: UUID,
    thread_id: UUID,
    latest_message: ChatMessage | None,
) -> tuple[TextAnnotation, ...]:
    admit_chat_annotations(
        requests=[item for item in requests if isinstance(item, ChatAnnotation)],
        thread_id=thread_id,
        latest_message=latest_message,
    )
    artifacts = [item for item in requests if isinstance(item, ArtifactAnnotation)]
    if artifacts:
        rows = await session.execute(
            select(ProjectMarkdownArtifact.id, ProjectMarkdownArtifact.filename).where(
                ProjectMarkdownArtifact.project_id == project_id,
                ProjectMarkdownArtifact.id.in_(
                    {item.source_artifact_id for item in artifacts}
                ),
            )
        )
        filenames = {artifact_id: filename for artifact_id, filename in rows}
        for item in artifacts:
            if filenames.get(item.source_artifact_id) != item.source_filename:
                raise ChatAnnotationContextInvalidError()
    # Like chat quotations, rendered text is user-owned context. Preserve the
    # captured version and quote even if a later agent turn overwrote the file.
    return tuple(requests)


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
