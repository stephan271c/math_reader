from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

from fastapi import HTTPException, Request, status
from langchain_core.messages import BaseMessage, HumanMessage, RemoveMessage
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.enums import ChatMessageRole
from app.chat.graph.runtime import get_pdf_chat_graph
from app.chat.graph.types import PdfChatContext
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import ChatRepository
from app.chat.schemas import ChatEditRequest, ChatRerunRequest, ChatRunRequest
from app.projects.repository import ProjectsRepository

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PreparedChatRun:
    thread_id: UUID
    human_message_id: UUID
    graph_input: dict[str, Any]
    title_text: str
    context: PdfChatContext


class ChatRunService:
    """Prepare chat runs before streaming starts.

    The prepare methods commit and close the injected request session before
    returning. Streaming uses a fresh session, so callers must not touch this
    service session after preparation succeeds.
    """

    def __init__(self, session: AsyncSession, request: Request) -> None:
        self.session = session
        self.request = request
        self.repository = ChatRepository(session)

    async def prepare_new_run(
        self,
        *,
        thread_id: UUID,
        payload: ChatRunRequest,
    ) -> PreparedChatRun:
        thread = await require_thread(self.repository, thread_id)
        project_id = UUID(str(thread.project_id))
        document_ids = payload.document_ids
        if document_ids is None:
            document_ids = thread_document_ids(thread)
        await validate_document_scope(self.session, project_id, document_ids)

        if payload.document_ids is not None:
            thread.document_ids_json = [
                str(document_id) for document_id in document_ids
            ]
        if thread.title is None:
            thread.title = default_thread_title(payload.message)

        human_message_id = payload.message_id or uuid4()
        await self.repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content=payload.message,
            message_id=human_message_id,
            metadata_json={"selection": payload.selection}
            if payload.selection
            else None,
        )
        await self.session.commit()
        await self.session.close()

        return PreparedChatRun(
            thread_id=thread_id,
            human_message_id=human_message_id,
            graph_input={
                "messages": [
                    HumanMessage(content=payload.message, id=str(human_message_id))
                ]
            },
            title_text=payload.message,
            context=_context_from_payload(
                project_id=project_id,
                document_ids=document_ids,
                selection=payload.selection,
                payload=payload,
            ),
        )

    async def prepare_rerun(
        self,
        *,
        thread_id: UUID,
        assistant_message_id: UUID,
        payload: ChatRerunRequest,
    ) -> PreparedChatRun:
        thread = await require_thread(self.repository, thread_id)
        messages = await self.repository.list_messages(thread_id)
        assistant_message = _require_latest_assistant_message(
            messages, assistant_message_id
        )
        human_message = _human_before_message(messages, assistant_message)
        if human_message is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot rerun a response without a preceding user message.",
            )

        project_id = UUID(str(thread.project_id))
        document_ids = (
            payload.document_ids
            if payload.document_ids is not None
            else thread_document_ids(thread)
        )
        await validate_document_scope(self.session, project_id, document_ids)
        if payload.document_ids is not None:
            thread.document_ids_json = [
                str(document_id) for document_id in document_ids
            ]

        await self.repository.delete_messages([assistant_message])
        await self.session.commit()

        await _prune_graph_after_human(
            request=self.request,
            thread_id=thread_id,
            human_message=human_message,
        )
        await self.session.close()

        return PreparedChatRun(
            thread_id=thread_id,
            human_message_id=UUID(str(human_message.id)),
            graph_input={"messages": []},
            title_text=human_message.content,
            context=_context_from_payload(
                project_id=project_id,
                document_ids=document_ids,
                selection=_payload_selection_or_message_selection(
                    payload, human_message
                ),
                payload=payload,
            ),
        )

    async def prepare_edit(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        payload: ChatEditRequest,
    ) -> PreparedChatRun:
        thread = await require_thread(self.repository, thread_id)
        messages = await self.repository.list_messages(thread_id)
        human_message = _require_latest_human_message(messages, human_message_id)

        project_id = UUID(str(thread.project_id))
        document_ids = (
            payload.document_ids
            if payload.document_ids is not None
            else thread_document_ids(thread)
        )
        await validate_document_scope(self.session, project_id, document_ids)
        if payload.document_ids is not None:
            thread.document_ids_json = [
                str(document_id) for document_id in document_ids
            ]
        if thread.title is None:
            thread.title = default_thread_title(payload.message)

        next_metadata = _edited_message_metadata(payload, human_message)
        following_messages = _messages_after_message(messages, human_message)
        await self.repository.delete_messages(following_messages)
        human_message = await self.repository.update_message(
            human_message,
            content=payload.message,
            metadata_json=next_metadata,
        )
        await self.session.commit()

        await _prune_graph_after_human(
            request=self.request,
            thread_id=thread_id,
            human_message=human_message,
            replacement_text=payload.message,
        )
        await self.session.close()

        return PreparedChatRun(
            thread_id=thread_id,
            human_message_id=human_message_id,
            graph_input={"messages": []},
            title_text=payload.message,
            context=_context_from_payload(
                project_id=project_id,
                document_ids=document_ids,
                selection=_message_selection(human_message),
                payload=payload,
            ),
        )


def default_thread_title(text: str) -> str:
    title = " ".join(text.strip().split())
    return title[:80] if title else "New chat"


async def require_thread(repository: ChatRepository, thread_id: UUID) -> ChatThread:
    thread = await repository.get_thread(thread_id)
    if thread is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thread not found.",
        )
    return thread


def thread_document_ids(thread: ChatThread) -> list[UUID]:
    return [UUID(str(document_id)) for document_id in (thread.document_ids_json or [])]


async def validate_document_scope(
    session: AsyncSession,
    project_id: UUID,
    document_ids: list[UUID],
) -> None:
    if not document_ids:
        return
    documents = await ProjectsRepository(session).list_documents(project_id)
    linked_document_ids = {document.id for document in documents}
    missing = [
        str(document_id)
        for document_id in document_ids
        if document_id not in linked_document_ids
    ]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Documents are not linked to the project: {', '.join(missing)}",
        )


def _context_from_payload(
    *,
    project_id: UUID,
    document_ids: list[UUID],
    selection: Any,
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
) -> PdfChatContext:
    return {
        "project_id": str(project_id),
        "document_ids": [str(document_id) for document_id in document_ids],
        "selection": selection,
        "currentPdfName": payload.currentPdfName,
        "currentPdfDocumentId": payload.currentPdfDocumentId,
        "agentModel": payload.agentModel,
        "agentApiKey": payload.agentApiKey,
        "agentProvider": payload.agentProvider,
        "agentBaseUrl": payload.agentBaseUrl,
        "agentReasoningEffort": payload.agentReasoningEffort,
    }


async def _prune_graph_after_human(
    *,
    request: Request,
    thread_id: UUID,
    human_message: ChatMessage,
    replacement_text: str | None = None,
) -> None:
    graph = await get_pdf_chat_graph(request)
    config = {"configurable": {"thread_id": str(thread_id)}}
    state = await graph.aget_state(config)
    graph_messages = state.values.get("messages", []) if state.values else []
    target_id = str(human_message.id)
    updates: list[BaseMessage] = []
    found_target = False

    for message in graph_messages:
        message_id = getattr(message, "id", None)
        if message_id == target_id:
            found_target = True
            if replacement_text is not None:
                updates.append(HumanMessage(content=replacement_text, id=target_id))
            continue
        if found_target and message_id:
            updates.append(RemoveMessage(id=str(message_id)))

    if not found_target:
        logger.warning(
            "Chat graph state for thread %s did not contain human message %s; "
            "adding the message before rewritten run.",
            thread_id,
            human_message.id,
        )
        updates.append(
            HumanMessage(
                content=(
                    replacement_text
                    if replacement_text is not None
                    else human_message.content
                ),
                id=target_id,
            )
        )

    if updates:
        await graph.aupdate_state(config, {"messages": updates})


def _require_latest_assistant_message(
    messages: list[ChatMessage],
    message_id: UUID,
) -> ChatMessage:
    if not messages or UUID(str(messages[-1].id)) != message_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only the latest assistant response can be rerun.",
        )
    message = messages[-1]
    if message.role != ChatMessageRole.ai:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The target message is not an assistant response.",
        )
    return message


def _require_latest_human_message(
    messages: list[ChatMessage],
    message_id: UUID,
) -> ChatMessage:
    target = next(
        (message for message in messages if UUID(str(message.id)) == message_id),
        None,
    )
    if target is None or target.role != ChatMessageRole.human:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The target message is not a user message.",
        )
    latest_human = next(
        (
            message
            for message in reversed(messages)
            if message.role == ChatMessageRole.human
        ),
        None,
    )
    if latest_human is None or UUID(str(latest_human.id)) != message_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only the latest user message can be edited.",
        )
    return target


def _human_before_message(
    messages: list[ChatMessage],
    target: ChatMessage,
) -> ChatMessage | None:
    for message in reversed(messages[: messages.index(target)]):
        if message.role == ChatMessageRole.human:
            return message
    return None


def _messages_after_message(
    messages: list[ChatMessage],
    target: ChatMessage,
) -> list[ChatMessage]:
    try:
        index = messages.index(target)
    except ValueError:
        return []
    return messages[index + 1 :]


def _edited_message_metadata(
    payload: ChatEditRequest,
    human_message: ChatMessage,
) -> dict | None:
    if "selection" not in payload.model_fields_set:
        return human_message.metadata_json
    return {"selection": payload.selection} if payload.selection else None


def _payload_selection_or_message_selection(
    payload: ChatRerunRequest,
    human_message: ChatMessage,
) -> Any:
    if "selection" in payload.model_fields_set:
        return payload.selection
    return _message_selection(human_message)


def _message_selection(message: ChatMessage) -> Any:
    if not isinstance(message.metadata_json, dict):
        return None
    return message.metadata_json.get("selection")
