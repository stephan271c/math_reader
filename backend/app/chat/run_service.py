from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID, uuid4

from fastapi import HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.enums import ChatMessageRole
from app.chat.agent.generated_context import (
    CurrentPdfContext,
    GeneratedContextMessageDraft,
    build_turn_agent_messages,
    build_turn_generated_context,
    context_event,
    current_pdf_page_from_context_message,
    current_pdf_from_context_message,
)
from app.chat.agent.context_rendering import build_project_documents_context
from app.chat.agent.page_context import (
    current_page_context_key,
    resolve_current_page_context,
)
from app.chat.agent.runtime import get_pdf_chat_checkpoint_history
from app.chat.agent.types import (
    ChatMessageMetadata,
    CurrentPdfPageContext,
    PdfChatContext,
    PdfChatContextBaseline,
    ProjectDocumentContextItem,
    ProjectDocumentsContext,
    SelectionInput,
)
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import ChatRepository
from app.chat.schemas import ChatEditRequest, ChatRerunRequest, ChatRunRequest
from app.projects.repository import ProjectsRepository

OCR_READY_STATUSES = {
    "ocr_ready",
    "statements_pending",
    "statements_ready",
    "indexing_pending",
    "chunks_pending",
    "indexed",
    "indexing_failed",
    "statement_failed",
}


@dataclass(slots=True)
class PreparedChatRun:
    thread_id: UUID
    human_message_id: UUID
    turn_id: UUID
    agent_input: dict[str, Any]
    title_text: str
    context: PdfChatContext
    checkpoint_id: str | None = None
    replacement_plan: ChatReplacementPlan | None = None


@dataclass(slots=True)
class ChatMessageUpdatePlan:
    message_id: UUID
    content: str
    metadata_json: ChatMessageMetadata | None
    turn_id: UUID


@dataclass(slots=True)
class ChatReplacementPlan:
    expected_tail_message_ids: tuple[UUID, ...]
    human_message_id: UUID
    turn_id: UUID
    delete_message_ids: tuple[UUID, ...] = ()
    update_human_message: ChatMessageUpdatePlan | None = None
    context_messages: tuple[GeneratedContextMessageDraft, ...] = ()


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
        turn_id = uuid4()
        messages = await self.repository.list_messages(thread_id)
        current_pdf = _current_pdf_from_payload(payload)
        current_page = await _current_page_from_payload(
            session=self.session,
            project_id=loaded.project_id,
            payload=payload,
        )
        current_pdf = _current_pdf_with_page(current_pdf, current_page)
        baseline = await _ensure_context_baseline(
            session=self.session,
            thread=loaded.thread,
            project_id=loaded.project_id,
            current_pdf=current_pdf,
            current_page=current_page,
        )
        project_documents = baseline.get("projectDocuments")
        project_documents_added = await _project_documents_added(
            session=self.session,
            project_id=loaded.project_id,
            baseline=baseline,
            messages=messages,
            human_message_id=human_message_id,
        )
        context_messages = build_turn_generated_context(
            human_message_id=human_message_id,
            selection=payload.selection,
            current_pdf=current_pdf,
            include_reading_position=_should_add_new_reading_position(
                page=current_page,
                baseline=baseline,
                messages=messages,
            ),
            project_documents_added=project_documents_added,
        )
        await self.repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            context_messages=context_messages,
        )
        await self.repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content=payload.message,
            message_id=human_message_id,
            metadata_json=_message_metadata_from_selection(payload.selection),
            turn_id=turn_id,
        )
        await self._commit_and_close()

        return _prepared_run(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            title_text=payload.message,
            context=_chat_context(
                project_id=loaded.project_id,
                selection=payload.selection,
                current_pdf=current_pdf,
                current_page=current_page,
                project_documents=project_documents,
                baseline=baseline,
                payload=payload,
            ),
            agent_input={
                "messages": build_turn_agent_messages(
                    human_message_id=human_message_id,
                    human_content=payload.message,
                    generated_context=context_messages,
                )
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
        turn_id = _message_turn_id(human_message)
        if turn_id is None:
            await self.session.close()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot replay this turn because it was created before turn tracking was available.",
            )

        checkpoint_history = await get_pdf_chat_checkpoint_history(self.request)
        checkpoint_id = await checkpoint_history.checkpoint_before_turn(
            thread_id=thread_id,
            turn_id=turn_id,
        )
        if checkpoint_id is None:
            await self.session.close()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot rerun this response because its checkpoint history is unavailable.",
            )
        human_message_id = UUID(str(human_message.id))
        assistant_id = UUID(str(assistant_message.id))
        selection = _payload_selection_or_message_selection(payload, human_message)
        current_pdf = _current_pdf_for_turn(
            payload=payload,
            messages=messages,
            human_message_id=human_message_id,
        )
        current_page = await _current_page_for_turn(
            session=self.session,
            project_id=loaded.project_id,
            payload=payload,
            messages=messages,
            human_message_id=human_message_id,
        )
        current_pdf = _current_pdf_with_page(current_pdf, current_page)
        baseline = await _ensure_context_baseline(
            session=self.session,
            thread=loaded.thread,
            project_id=loaded.project_id,
            current_pdf=current_pdf,
            current_page=current_page,
        )
        project_documents = baseline.get("projectDocuments")
        await self.session.commit()
        await self.session.close()
        context_messages = build_turn_generated_context(
            human_message_id=human_message_id,
            selection=selection,
            current_pdf=current_pdf,
            include_reading_position=_should_preserve_or_add_replay_reading_position(
                page=current_page,
                baseline=baseline,
            ),
            project_documents_added=_project_documents_from_turn(
                messages,
                human_message_id,
            ),
        )
        return _prepared_run(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            title_text=human_message.content,
            context=_chat_context(
                project_id=loaded.project_id,
                selection=selection,
                current_pdf=current_pdf,
                current_page=current_page,
                project_documents=project_documents,
                baseline=baseline,
                payload=payload,
            ),
            agent_input={
                "messages": build_turn_agent_messages(
                    human_message_id=human_message_id,
                    human_content=human_message.content,
                    generated_context=context_messages,
                )
            },
            checkpoint_id=checkpoint_id,
            replacement_plan=ChatReplacementPlan(
                expected_tail_message_ids=(assistant_id,),
                human_message_id=human_message_id,
                turn_id=turn_id,
                delete_message_ids=(assistant_id,),
                context_messages=context_messages,
            ),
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

        next_metadata = _edited_message_metadata(payload, human_message)
        following_messages = _messages_after_message(messages, human_message)
        turn_id = _message_turn_id(human_message)
        if turn_id is None:
            await self.session.close()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot replay this turn because it was created before turn tracking was available.",
            )

        checkpoint_history = await get_pdf_chat_checkpoint_history(self.request)
        checkpoint_id = await checkpoint_history.checkpoint_before_turn(
            thread_id=thread_id,
            turn_id=turn_id,
        )
        if checkpoint_id is None:
            await self.session.close()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot edit this message because its checkpoint history is unavailable.",
            )
        current_pdf = _current_pdf_for_turn(
            payload=payload,
            messages=messages,
            human_message_id=human_message_id,
        )
        current_page = await _current_page_for_turn(
            session=self.session,
            project_id=loaded.project_id,
            payload=payload,
            messages=messages,
            human_message_id=human_message_id,
        )
        current_pdf = _current_pdf_with_page(current_pdf, current_page)
        baseline = await _ensure_context_baseline(
            session=self.session,
            thread=loaded.thread,
            project_id=loaded.project_id,
            current_pdf=current_pdf,
            current_page=current_page,
        )
        project_documents = baseline.get("projectDocuments")
        await self.session.commit()
        context_messages = build_turn_generated_context(
            human_message_id=human_message_id,
            selection=_metadata_selection(next_metadata),
            current_pdf=current_pdf,
            include_reading_position=_should_preserve_or_add_replay_reading_position(
                page=current_page,
                baseline=baseline,
            ),
            project_documents_added=_project_documents_from_turn(
                messages,
                human_message_id,
            ),
        )
        agent_input = {
            "messages": build_turn_agent_messages(
                human_message_id=human_message_id,
                human_content=payload.message,
                generated_context=context_messages,
            )
        }
        await self.session.close()

        following_message_ids = tuple(
            UUID(str(message.id)) for message in following_messages
        )
        return _prepared_run(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            title_text=payload.message,
            context=_chat_context(
                project_id=loaded.project_id,
                selection=_metadata_selection(next_metadata),
                current_pdf=current_pdf,
                current_page=current_page,
                project_documents=project_documents,
                baseline=baseline,
                payload=payload,
            ),
            agent_input=agent_input,
            checkpoint_id=checkpoint_id,
            replacement_plan=ChatReplacementPlan(
                expected_tail_message_ids=(human_message_id, *following_message_ids),
                human_message_id=human_message_id,
                turn_id=turn_id,
                delete_message_ids=following_message_ids,
                update_human_message=ChatMessageUpdatePlan(
                    message_id=human_message_id,
                    content=payload.message,
                    metadata_json=next_metadata,
                    turn_id=turn_id,
                ),
                context_messages=context_messages,
            ),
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


def _message_metadata_from_selection(
    selection: SelectionInput | None,
) -> ChatMessageMetadata | None:
    return {"selection": selection} if selection is not None else None


def _prepared_run(
    *,
    thread_id: UUID,
    human_message_id: UUID,
    turn_id: UUID,
    title_text: str,
    context: PdfChatContext,
    agent_input: dict[str, Any],
    checkpoint_id: str | None = None,
    replacement_plan: ChatReplacementPlan | None = None,
) -> PreparedChatRun:
    return PreparedChatRun(
        thread_id=thread_id,
        human_message_id=human_message_id,
        turn_id=turn_id,
        agent_input=agent_input,
        title_text=title_text,
        context=context,
        checkpoint_id=checkpoint_id,
        replacement_plan=replacement_plan,
    )


def _chat_context(
    *,
    project_id: UUID,
    selection: SelectionInput | None,
    current_pdf: CurrentPdfContext,
    current_page: CurrentPdfPageContext | None,
    project_documents: ProjectDocumentsContext | None,
    baseline: PdfChatContextBaseline,
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
) -> PdfChatContext:
    context: PdfChatContext = {
        "project_id": str(project_id),
        "selection": selection,
        "currentPdfName": current_pdf.name,
        "currentPdfDocumentId": current_pdf.document_id,
        "currentPdfPage": current_page,
        "contextBaseline": baseline,
        "agentModel": payload.agentModel,
        "agentApiKey": payload.agentApiKey,
        "agentProvider": payload.agentProvider,
        "agentBaseUrl": payload.agentBaseUrl,
        "agentReasoningEffort": payload.agentReasoningEffort,
    }
    if project_documents is not None:
        context["projectDocuments"] = project_documents
    return context


async def _ensure_context_baseline(
    *,
    session: AsyncSession,
    thread: ChatThread,
    project_id: UUID,
    current_pdf: CurrentPdfContext,
    current_page: CurrentPdfPageContext | None,
) -> PdfChatContextBaseline:
    metadata = thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
    existing = metadata.get("context_baseline")
    if isinstance(existing, dict):
        return cast(PdfChatContextBaseline, existing)

    documents = await ProjectsRepository(session).list_documents(project_id)
    baseline: PdfChatContextBaseline = {
        "projectDocuments": build_project_documents_context(
            documents=documents,
            current_document_id=current_pdf.document_id,
        ),
        "projectDocumentIds": [str(document.id) for document in documents],
        "initialCurrentPdfName": current_pdf.name,
        "initialCurrentPdfPage": current_page,
    }
    thread.metadata_json = {**metadata, "context_baseline": baseline}
    await session.flush()
    return baseline


async def _current_page_from_payload(
    *,
    session: AsyncSession,
    project_id: UUID,
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
) -> CurrentPdfPageContext | None:
    if payload.currentPdfPage is None:
        return None
    try:
        return await resolve_current_page_context(
            session=session,
            project_id=project_id,
            page=payload.currentPdfPage,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


async def _current_page_for_turn(
    *,
    session: AsyncSession,
    project_id: UUID,
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
    messages: list[ChatMessage],
    human_message_id: UUID,
) -> CurrentPdfPageContext | None:
    if "currentPdfPage" in payload.model_fields_set:
        return await _current_page_from_payload(
            session=session,
            project_id=project_id,
            payload=payload,
        )
    return _current_page_from_existing_context(messages, human_message_id)


def _current_pdf_with_page(
    current_pdf: CurrentPdfContext,
    current_page: CurrentPdfPageContext | None,
) -> CurrentPdfContext:
    return CurrentPdfContext(
        name=current_pdf.name,
        document_id=current_pdf.document_id
        or (current_page["document_id"] if current_page else None),
        page=current_page,
    )


async def _project_documents_added(
    *,
    session: AsyncSession,
    project_id: UUID,
    baseline: PdfChatContextBaseline,
    messages: list[ChatMessage],
    human_message_id: UUID,
) -> tuple[ProjectDocumentContextItem, ...]:
    baseline_ids = set(baseline.get("projectDocumentIds") or [])
    if not baseline_ids:
        baseline_documents = baseline.get("projectDocuments")
        baseline_ids = (
            {item["id"] for item in baseline_documents["items"]}
            if baseline_documents
            else set()
        )
    added_ids = _project_document_added_ids(messages, exclude_human_id=human_message_id)
    documents = await ProjectsRepository(session).list_documents(project_id)
    drafts: list[ProjectDocumentContextItem] = []
    for document in documents:
        document_id = str(document.id)
        if document_id in baseline_ids or document_id in added_ids:
            continue
        drafts.append(
            {
                "id": document_id,
                "title": document.title,
                "status": document.status.value,
                "has_ocr": bool(
                    document.artifact and document.artifact.ocr_markdown_sha256
                )
                or document.status.value in OCR_READY_STATUSES,
                "is_current": False,
            }
        )
    return tuple(drafts)


def _project_documents_from_turn(
    messages: list[ChatMessage],
    human_message_id: UUID,
) -> tuple[ProjectDocumentContextItem, ...]:
    items: list[ProjectDocumentContextItem] = []
    for message in messages:
        if context_event(message) != "project_document_added":
            continue
        metadata = message.metadata_json
        if not isinstance(metadata, dict):
            continue
        if metadata.get("human_message_id") != str(human_message_id):
            continue
        item = metadata.get("project_document")
        if isinstance(item, dict):
            items.append(cast(ProjectDocumentContextItem, item))
    return tuple(items)


def _project_document_added_ids(
    messages: list[ChatMessage],
    *,
    exclude_human_id: UUID,
) -> set[str]:
    ids: set[str] = set()
    for message in messages:
        if context_event(message) != "project_document_added":
            continue
        metadata = message.metadata_json
        if not isinstance(metadata, dict):
            continue
        if metadata.get("human_message_id") == str(exclude_human_id):
            continue
        item = metadata.get("project_document")
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            ids.add(item["id"])
    return ids


def _should_add_new_reading_position(
    *,
    page: CurrentPdfPageContext | None,
    baseline: PdfChatContextBaseline,
    messages: list[ChatMessage],
) -> bool:
    if page is None:
        return False
    page_key = current_page_context_key(page)
    if page_key == current_page_context_key(baseline.get("initialCurrentPdfPage")):
        return False
    latest = _latest_reading_position_page(messages)
    return page_key != current_page_context_key(latest)


def _should_preserve_or_add_replay_reading_position(
    *,
    page: CurrentPdfPageContext | None,
    baseline: PdfChatContextBaseline,
) -> bool:
    if page is None:
        return False
    return current_page_context_key(page) != current_page_context_key(
        baseline.get("initialCurrentPdfPage")
    )


def _latest_reading_position_page(
    messages: list[ChatMessage],
) -> CurrentPdfPageContext | None:
    for message in reversed(messages):
        if context_event(message) != "reading_position":
            continue
        page = current_pdf_page_from_context_message(message)
        if page is not None:
            return page
    return None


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
) -> ChatMessageMetadata | None:
    if "selection" not in payload.model_fields_set:
        return _coerce_chat_message_metadata(human_message.metadata_json)
    return {"selection": payload.selection} if payload.selection else None


def _payload_selection_or_message_selection(
    payload: ChatRerunRequest,
    human_message: ChatMessage,
) -> SelectionInput | None:
    if "selection" in payload.model_fields_set:
        return payload.selection
    return _message_selection(human_message)


def _current_pdf_for_turn(
    *,
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
    messages: list[ChatMessage],
    human_message_id: UUID,
) -> CurrentPdfContext:
    if _payload_sets_current_pdf(payload):
        return _current_pdf_from_payload(payload)
    current_pdf = _current_pdf_from_existing_context(messages, human_message_id)
    if current_pdf is not None:
        return current_pdf
    return _current_pdf_from_payload(payload)


def _current_pdf_from_payload(
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
) -> CurrentPdfContext:
    return CurrentPdfContext(
        name=payload.currentPdfName,
        document_id=payload.currentPdfDocumentId,
    )


def _payload_sets_current_pdf(
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
) -> bool:
    return (
        "currentPdfName" in payload.model_fields_set
        or "currentPdfDocumentId" in payload.model_fields_set
    )


def _current_pdf_from_existing_context(
    messages: list[ChatMessage],
    human_message_id: UUID,
) -> CurrentPdfContext | None:
    for message in messages:
        metadata = message.metadata_json
        if not isinstance(metadata, dict):
            continue
        if metadata.get("human_message_id") != str(human_message_id):
            continue
        if context_event(message) != "reading_position":
            continue
        current_pdf = current_pdf_from_context_message(message)
        if current_pdf is not None:
            return current_pdf
    return None


def _current_page_from_existing_context(
    messages: list[ChatMessage],
    human_message_id: UUID,
) -> CurrentPdfPageContext | None:
    for message in messages:
        metadata = message.metadata_json
        if not isinstance(metadata, dict):
            continue
        if metadata.get("human_message_id") != str(human_message_id):
            continue
        if context_event(message) != "reading_position":
            continue
        page = current_pdf_page_from_context_message(message)
        if page is not None:
            return page
    return None


def _message_selection(message: ChatMessage) -> SelectionInput | None:
    if not isinstance(message.metadata_json, dict):
        return None
    return _metadata_selection(message.metadata_json)


def _metadata_selection(metadata_json: dict[str, Any] | None) -> SelectionInput | None:
    if not isinstance(metadata_json, dict):
        return None
    return _parse_selection_input(metadata_json.get("selection"))


def _coerce_chat_message_metadata(
    metadata_json: dict[str, Any] | None,
) -> ChatMessageMetadata | None:
    if not isinstance(metadata_json, dict):
        return None
    return cast(ChatMessageMetadata, metadata_json)


def _parse_selection_input(value: object) -> SelectionInput | None:
    if not isinstance(value, dict):
        return None
    if not isinstance(value.get("document_id"), str):
        return None
    if not isinstance(value.get("text"), str):
        return None
    if not isinstance(value.get("pages"), list):
        return None
    return cast(SelectionInput, value)


def _message_turn_id(message: ChatMessage) -> UUID | None:
    turn_id = getattr(message, "turn_id", None)
    return UUID(str(turn_id)) if turn_id is not None else None
