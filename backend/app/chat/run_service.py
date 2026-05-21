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

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PreparedChatRun:
    thread_id: UUID
    human_message_id: UUID
    graph_input: dict[str, Any]
    title_text: str
    context: PdfChatContext


@dataclass(slots=True)
class _LoadedThread:
    thread: ChatThread
    project_id: UUID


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
        loaded = await _load_thread(self.repository, thread_id)
        _ensure_thread_title(loaded.thread, payload.message)

        human_message_id = payload.message_id or uuid4()
        await self.repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content=payload.message,
            message_id=human_message_id,
            metadata_json=_message_metadata_from_selection(payload.selection),
        )
        await self._commit_and_close()

        return _prepared_run(
            thread_id=thread_id,
            human_message_id=human_message_id,
            title_text=payload.message,
            context=_chat_context(
                project_id=loaded.project_id,
                selection=payload.selection,
                payload=payload,
            ),
            graph_input={
                "messages": [
                    HumanMessage(content=payload.message, id=str(human_message_id))
                ]
            },
        )

    async def prepare_rerun(
        self,
        *,
        thread_id: UUID,
        assistant_message_id: UUID,
        payload: ChatRerunRequest,
    ) -> PreparedChatRun:
        loaded = await _load_thread(self.repository, thread_id)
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

        await self.repository.delete_messages([assistant_message])
        await self.session.commit()

        await _GraphPruner(self.request).prune_after_human(
            thread_id=thread_id, human_message=human_message
        )
        await self.session.close()

        selection = _payload_selection_or_message_selection(payload, human_message)
        return _prepared_run(
            thread_id=thread_id,
            human_message_id=UUID(str(human_message.id)),
            title_text=human_message.content,
            context=_chat_context(
                project_id=loaded.project_id,
                selection=selection,
                payload=payload,
            ),
            graph_input={"messages": []},
        )

    async def prepare_edit(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        payload: ChatEditRequest,
    ) -> PreparedChatRun:
        loaded = await _load_thread(self.repository, thread_id)
        messages = await self.repository.list_messages(thread_id)
        human_message = _require_latest_human_message(messages, human_message_id)

        _ensure_thread_title(loaded.thread, payload.message)

        next_metadata = _edited_message_metadata(payload, human_message)
        following_messages = _messages_after_message(messages, human_message)
        await self.repository.delete_messages(following_messages)
        human_message = await self.repository.update_message(
            human_message,
            content=payload.message,
            metadata_json=next_metadata,
        )
        await self.session.commit()

        await _GraphPruner(self.request).prune_after_human(
            thread_id=thread_id,
            human_message=human_message,
            replacement_text=payload.message,
        )
        await self.session.close()

        return _prepared_run(
            thread_id=thread_id,
            human_message_id=human_message_id,
            title_text=payload.message,
            context=_chat_context(
                project_id=loaded.project_id,
                selection=_message_selection(human_message),
                payload=payload,
            ),
            graph_input={"messages": []},
        )

    async def _commit_and_close(self) -> None:
        await self.session.commit()
        await self.session.close()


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


async def _load_thread(repository: ChatRepository, thread_id: UUID) -> _LoadedThread:
    thread = await require_thread(repository, thread_id)
    return _LoadedThread(thread=thread, project_id=UUID(str(thread.project_id)))


def _ensure_thread_title(thread: ChatThread, text: str) -> None:
    if thread.title is None:
        thread.title = default_thread_title(text)


def _message_metadata_from_selection(selection: Any) -> dict | None:
    return {"selection": selection} if selection else None


def _prepared_run(
    *,
    thread_id: UUID,
    human_message_id: UUID,
    title_text: str,
    context: PdfChatContext,
    graph_input: dict[str, Any],
) -> PreparedChatRun:
    return PreparedChatRun(
        thread_id=thread_id,
        human_message_id=human_message_id,
        graph_input=graph_input,
        title_text=title_text,
        context=context,
    )


def _chat_context(
    *,
    project_id: UUID,
    selection: Any,
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
) -> PdfChatContext:
    return {
        "project_id": str(project_id),
        "selection": selection,
        "currentPdfName": payload.currentPdfName,
        "currentPdfDocumentId": payload.currentPdfDocumentId,
        "agentModel": payload.agentModel,
        "agentApiKey": payload.agentApiKey,
        "agentProvider": payload.agentProvider,
        "agentBaseUrl": payload.agentBaseUrl,
        "agentReasoningEffort": payload.agentReasoningEffort,
    }


class _GraphPruner:
    def __init__(self, request: Request) -> None:
        self.request = request

    async def prune_after_human(
        self,
        *,
        thread_id: UUID,
        human_message: ChatMessage,
        replacement_text: str | None = None,
    ) -> None:
        graph = await get_pdf_chat_graph(self.request)
        config = {"configurable": {"thread_id": str(thread_id)}}
        state = await graph.aget_state(config)
        graph_messages = state.values.get("messages", []) if state.values else []

        updates, found_target = _graph_prune_updates(
            graph_messages=graph_messages,
            human_message=human_message,
            replacement_text=replacement_text,
        )

        if not found_target:
            logger.warning(
                "Chat graph state for thread %s did not contain human message %s; "
                "adding the message before rewritten run.",
                thread_id,
                human_message.id,
            )

        if updates:
            await graph.aupdate_state(config, {"messages": updates})


def _graph_prune_updates(
    *,
    graph_messages: list[Any],
    human_message: ChatMessage,
    replacement_text: str | None,
) -> tuple[list[BaseMessage], bool]:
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

    return updates, found_target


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
