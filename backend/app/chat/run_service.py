from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID, uuid4

from fastapi import HTTPException, Request, status
from langchain_core.messages import HumanMessage, SystemMessage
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
from app.chat.agent.context_rendering import (
    build_project_document_context_item,
    build_project_documents_context,
)
from app.chat.agent.page_context import (
    current_page_context_key,
    resolve_current_page_context,
)
from app.chat.agent.prompt import build_pdf_chat_system_prompt
from app.chat.agent.runtime import get_pdf_chat_checkpoint_history
from app.chat.agent.types import (
    ChatMessageMetadata,
    CurrentPdfPageContext,
    PdfChatContext,
    PdfChatContextBaseline,
    ProjectDocumentContextEvent,
    ProjectDocumentContextItem,
    ProjectDocumentSnapshotContext,
    ProjectDocumentsContext,
    SelectionInput,
)
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import ChatRepository
from app.chat.schemas import ChatEditRequest, ChatRerunRequest, ChatRunRequest
from app.projects.repository import ProjectDocumentSnapshot, ProjectsRepository
from app.selection_debug_metrics import sanitize_selection_debug_metrics

logger = logging.getLogger(__name__)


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


@dataclass(slots=True)
class _ProjectDocumentLoader:
    session: AsyncSession
    project_id: UUID
    _documents: list[ProjectDocumentSnapshot] | None = None

    async def list(self) -> list[ProjectDocumentSnapshot]:
        if self._documents is None:
            self._documents = await ProjectsRepository(
                self.session
            ).list_document_snapshots(self.project_id)
        return self._documents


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
        document_loader = _ProjectDocumentLoader(
            session=self.session,
            project_id=loaded.project_id,
        )
        human_message_id = payload.message_id or uuid4()
        turn_id = uuid4()
        current_pdf = _current_pdf_from_payload(payload)
        current_page = await _current_page_from_payload(
            session=self.session,
            project_id=loaded.project_id,
            payload=payload,
            document_loader=document_loader,
        )
        selection = _selection_without_debug_metrics(payload.selection)
        _log_selection_debug_metrics(
            selection=payload.selection,
            thread_id=thread_id,
            human_message_id=human_message_id,
        )
        current_pdf = _current_pdf_with_page(current_pdf, current_page)
        baseline = await _ensure_context_baseline(
            thread=loaded.thread,
            current_pdf=current_pdf,
            current_page=current_page,
            document_loader=document_loader,
        )
        project_documents = baseline.get("projectDocuments")
        is_initial_turn = (
            await self.repository.get_latest_visible_message(thread_id)
        ) is None
        prior_document_context_messages = (
            await self.repository.list_prior_generated_document_context_messages(
                thread_id=thread_id,
                exclude_human_id=human_message_id,
            )
        )
        project_documents_added = await _project_documents_added(
            baseline=baseline,
            messages=prior_document_context_messages,
            human_message_id=human_message_id,
            document_loader=document_loader,
        )
        project_documents_changed = await _project_documents_changed(
            baseline=baseline,
            messages=prior_document_context_messages,
            human_message_id=human_message_id,
            document_loader=document_loader,
        )
        context_messages = build_turn_generated_context(
            human_message_id=human_message_id,
            selection=selection,
            current_pdf=current_pdf,
            include_reading_position=_should_add_new_reading_position(
                page=current_page,
                baseline=baseline,
                latest_reading_position=await self.repository.get_latest_reading_position_context_page(
                    thread_id
                ),
            ),
            project_documents_added=project_documents_added,
            project_documents_changed=project_documents_changed,
        )
        await self.repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content=payload.message,
            message_id=human_message_id,
            metadata_json=_message_metadata_from_selection(selection),
            turn_id=turn_id,
        )
        await self.repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            context_messages=context_messages,
        )
        await self._commit_and_close()

        chat_context = _chat_context(
            project_id=loaded.project_id,
            selection=selection,
            current_pdf=current_pdf,
            current_page=current_page,
            project_documents=project_documents,
            baseline=baseline,
            payload=payload,
        )
        return _prepared_run(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            title_text=payload.message,
            context=chat_context,
            agent_input=_build_agent_input(
                human_message_id=human_message_id,
                human_content=payload.message,
                generated_context=context_messages,
                context=chat_context,
                is_initial_turn=is_initial_turn,
            ),
        )

    async def prepare_rerun(
        self,
        *,
        thread_id: UUID,
        assistant_message_id: UUID,
        payload: ChatRerunRequest,
    ) -> PreparedChatRun:
        loaded = await _load_thread(self.repository, thread_id)
        document_loader = _ProjectDocumentLoader(
            session=self.session,
            project_id=loaded.project_id,
        )
        latest_message = await self.repository.get_latest_visible_message(thread_id)
        assistant_message = _require_latest_assistant_message(
            latest_message, assistant_message_id
        )
        human_message = await self.repository.get_human_message_before(
            thread_id=thread_id,
            message=assistant_message,
        )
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
        is_initial_turn = (
            await self.repository.get_visible_message_before(
                thread_id=thread_id,
                message=human_message,
            )
        ) is None
        existing_context_messages = (
            await self.repository.list_generated_context_messages_for_human(
                thread_id=thread_id,
                human_message_id=human_message_id,
            )
        )
        selection = _payload_selection_or_message_selection(payload, human_message)
        current_pdf = _current_pdf_for_turn(
            payload=payload,
            messages=existing_context_messages,
            human_message_id=human_message_id,
        )
        current_page = await _current_page_for_turn(
            session=self.session,
            project_id=loaded.project_id,
            payload=payload,
            messages=existing_context_messages,
            human_message_id=human_message_id,
            document_loader=document_loader,
        )
        current_pdf = _current_pdf_with_page(current_pdf, current_page)
        baseline = await _ensure_context_baseline(
            thread=loaded.thread,
            current_pdf=current_pdf,
            current_page=current_page,
            document_loader=document_loader,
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
                existing_context_messages,
                human_message_id,
                event="project_document_added",
            ),
            project_documents_changed=_project_documents_from_turn(
                existing_context_messages,
                human_message_id,
                event="project_document_changed",
            ),
        )
        chat_context = _chat_context(
            project_id=loaded.project_id,
            selection=selection,
            current_pdf=current_pdf,
            current_page=current_page,
            project_documents=project_documents,
            baseline=baseline,
            payload=payload,
        )
        return _prepared_run(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            title_text=human_message.content,
            context=chat_context,
            agent_input=_build_agent_input(
                human_message_id=human_message_id,
                human_content=human_message.content,
                generated_context=context_messages,
                context=chat_context,
                is_initial_turn=is_initial_turn,
            ),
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
        document_loader = _ProjectDocumentLoader(
            session=self.session,
            project_id=loaded.project_id,
        )
        human_message = await self.repository.get_message_by_role(
            thread_id=thread_id,
            message_id=human_message_id,
            role=ChatMessageRole.human,
        )
        latest_human_message = await self.repository.get_latest_human_message(thread_id)
        human_message = _require_latest_human_message(
            human_message,
            latest_human_message,
            human_message_id,
        )

        next_metadata = _edited_message_metadata(payload, human_message)
        following_messages = await self.repository.list_visible_messages_after(
            thread_id=thread_id,
            message=human_message,
        )
        is_initial_turn = (
            await self.repository.get_visible_message_before(
                thread_id=thread_id,
                message=human_message,
            )
        ) is None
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
        existing_context_messages = (
            await self.repository.list_generated_context_messages_for_human(
                thread_id=thread_id,
                human_message_id=human_message_id,
            )
        )
        current_pdf = _current_pdf_for_turn(
            payload=payload,
            messages=existing_context_messages,
            human_message_id=human_message_id,
        )
        current_page = await _current_page_for_turn(
            session=self.session,
            project_id=loaded.project_id,
            payload=payload,
            messages=existing_context_messages,
            human_message_id=human_message_id,
            document_loader=document_loader,
        )
        current_pdf = _current_pdf_with_page(current_pdf, current_page)
        baseline = await _ensure_context_baseline(
            thread=loaded.thread,
            current_pdf=current_pdf,
            current_page=current_page,
            document_loader=document_loader,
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
                existing_context_messages,
                human_message_id,
                event="project_document_added",
            ),
            project_documents_changed=_project_documents_from_turn(
                existing_context_messages,
                human_message_id,
                event="project_document_changed",
            ),
        )
        chat_context = _chat_context(
            project_id=loaded.project_id,
            selection=_metadata_selection(next_metadata),
            current_pdf=current_pdf,
            current_page=current_page,
            project_documents=project_documents,
            baseline=baseline,
            payload=payload,
        )
        agent_input = _build_agent_input(
            human_message_id=human_message_id,
            human_content=payload.message,
            generated_context=context_messages,
            context=chat_context,
            is_initial_turn=is_initial_turn,
        )
        await self.session.close()

        following_message_ids = tuple(
            UUID(str(message.id)) for message in following_messages
        )
        return _prepared_run(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            title_text=payload.message,
            context=chat_context,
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


async def require_thread(repository: ChatRepository, thread_id: UUID) -> ChatThread:
    thread = await repository.get_thread_basic(thread_id)
    if thread is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thread not found.",
        )
    return thread


async def _load_thread(repository: ChatRepository, thread_id: UUID) -> _LoadedThread:
    thread = await repository.get_thread_basic(thread_id)
    if thread is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thread not found.",
        )
    return _LoadedThread(thread=thread, project_id=UUID(str(thread.project_id)))


def _message_metadata_from_selection(
    selection: SelectionInput | None,
) -> ChatMessageMetadata | None:
    selection = _selection_without_debug_metrics(selection)
    return {"selection": selection} if selection is not None else None


def _selection_without_debug_metrics(
    selection: SelectionInput | None,
) -> SelectionInput | None:
    if selection is None:
        return None
    clean = dict(selection)
    clean.pop("debug_metrics", None)
    return cast(SelectionInput, clean)


def _log_selection_debug_metrics(
    *,
    selection: SelectionInput | None,
    thread_id: UUID,
    human_message_id: UUID,
) -> None:
    if selection is None:
        return
    metrics = sanitize_selection_debug_metrics(selection.get("debug_metrics"))
    if metrics is None:
        return
    payload = {
        "thread_id": str(thread_id),
        "human_message_id": str(human_message_id),
        "document_id": selection.get("document_id"),
        "metrics": metrics,
    }
    logger.info("selection_debug_metrics", extra={"selection_debug_metrics": payload})


def _build_agent_input(
    *,
    human_message_id: UUID,
    human_content: str,
    generated_context: Sequence[GeneratedContextMessageDraft],
    context: PdfChatContext,
    is_initial_turn: bool,
) -> dict[str, Any]:
    # Not backward compatible with checkpoints created when the base prompt was
    # injected by middleware instead of persisted in initial turn state.
    if not is_initial_turn:
        return {
            "messages": build_turn_agent_messages(
                human_message_id=human_message_id,
                human_content=human_content,
                generated_context=generated_context,
            )
        }

    chunks = [build_pdf_chat_system_prompt(context)]
    chunks.extend(draft.content for draft in generated_context)
    return {
        "messages": [
            SystemMessage(content="\n\n".join(chunks)),
            HumanMessage(content=human_content, id=str(human_message_id)),
        ]
    }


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
    thread: ChatThread,
    current_pdf: CurrentPdfContext,
    current_page: CurrentPdfPageContext | None,
    document_loader: _ProjectDocumentLoader,
) -> PdfChatContextBaseline:
    metadata = thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
    existing = metadata.get("context_baseline")
    if isinstance(existing, dict):
        return cast(PdfChatContextBaseline, existing)

    documents = await document_loader.list()
    baseline: PdfChatContextBaseline = {
        "projectDocuments": build_project_documents_context(
            documents=documents,
            current_document_id=current_pdf.document_id,
        ),
        "projectDocumentSnapshots": [
            cast(dict[str, Any], document.as_metadata()) for document in documents
        ],
        "initialCurrentPdfName": current_pdf.name,
        "initialCurrentPdfPage": current_page,
    }
    thread.metadata_json = {**metadata, "context_baseline": baseline}
    await document_loader.session.flush()
    return baseline


async def _current_page_from_payload(
    *,
    session: AsyncSession,
    project_id: UUID,
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
    document_loader: _ProjectDocumentLoader,
) -> CurrentPdfPageContext | None:
    if payload.currentPdfPage is None:
        return None
    try:
        return await resolve_current_page_context(
            session=session,
            project_id=project_id,
            page=payload.currentPdfPage,
            project_documents=await document_loader.list(),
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
    messages: Sequence[ChatMessage],
    human_message_id: UUID,
    document_loader: _ProjectDocumentLoader,
) -> CurrentPdfPageContext | None:
    if "currentPdfPage" in payload.model_fields_set:
        return await _current_page_from_payload(
            session=session,
            project_id=project_id,
            payload=payload,
            document_loader=document_loader,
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
    baseline: PdfChatContextBaseline,
    messages: Sequence[ChatMessage],
    human_message_id: UUID,
    document_loader: _ProjectDocumentLoader,
) -> tuple[ProjectDocumentContextEvent, ...]:
    known_snapshots = _latest_project_document_snapshots(
        baseline=baseline,
        messages=messages,
        exclude_human_id=human_message_id,
    )
    documents = await document_loader.list()
    drafts: list[ProjectDocumentContextEvent] = []
    for document in documents:
        if document.id in known_snapshots:
            continue
        drafts.append(_project_document_context_event(document))
    return tuple(drafts)


async def _project_documents_changed(
    *,
    baseline: PdfChatContextBaseline,
    messages: Sequence[ChatMessage],
    human_message_id: UUID,
    document_loader: _ProjectDocumentLoader,
) -> tuple[ProjectDocumentContextEvent, ...]:
    known_snapshots = _latest_project_document_snapshots(
        baseline=baseline,
        messages=messages,
        exclude_human_id=human_message_id,
    )
    if not known_snapshots:
        return ()

    documents = await document_loader.list()
    drafts: list[ProjectDocumentContextEvent] = []
    for document in documents:
        known_snapshot = known_snapshots.get(document.id)
        if known_snapshot is None:
            continue
        if _project_document_snapshot_changed(known_snapshot, document):
            drafts.append(_project_document_context_event(document))
    return tuple(drafts)


def _project_documents_from_turn(
    messages: Sequence[ChatMessage],
    human_message_id: UUID,
    *,
    event: str,
) -> tuple[ProjectDocumentContextEvent, ...]:
    events: list[ProjectDocumentContextEvent] = []
    for message in messages:
        if context_event(message) != event:
            continue
        metadata = message.metadata_json
        if not isinstance(metadata, dict):
            continue
        if metadata.get("human_message_id") != str(human_message_id):
            continue
        event_payload = _project_document_context_event_from_metadata(metadata)
        if event_payload is not None:
            events.append(event_payload)
    return tuple(events)


def _latest_project_document_snapshots(
    *,
    baseline: PdfChatContextBaseline,
    messages: Sequence[ChatMessage],
    exclude_human_id: UUID,
) -> dict[str, dict[str, Any]]:
    snapshots = dict(_baseline_project_document_snapshots(baseline))
    for message in messages:
        if context_event(message) not in {
            "project_document_added",
            "project_document_changed",
        }:
            continue
        metadata = message.metadata_json
        if not isinstance(metadata, dict):
            continue
        if metadata.get("human_message_id") == str(exclude_human_id):
            continue
        snapshot = _project_document_snapshot_from_metadata(metadata)
        if snapshot is not None:
            snapshots[snapshot["id"]] = snapshot
    return snapshots


def _project_document_context_event(
    document: ProjectDocumentSnapshot,
) -> ProjectDocumentContextEvent:
    return {
        "item": build_project_document_context_item(
            document,
            current_document_id=None,
        ),
        "snapshot": cast(ProjectDocumentSnapshotContext, document.as_metadata()),
    }


def _project_document_context_event_from_metadata(
    metadata: dict[str, Any],
) -> ProjectDocumentContextEvent | None:
    item = _coerce_project_document_context_item(metadata.get("project_document"))
    snapshot = _project_document_snapshot_from_metadata(metadata)
    if item is None or snapshot is None:
        return None
    return {
        "item": cast(ProjectDocumentContextItem, item),
        "snapshot": cast(ProjectDocumentSnapshotContext, snapshot),
    }


def _project_document_snapshot_from_metadata(
    metadata: dict[str, Any],
) -> dict[str, Any] | None:
    return _coerce_project_document_snapshot(metadata.get("project_document_snapshot"))


def _baseline_project_document_snapshots(
    baseline: PdfChatContextBaseline,
) -> dict[str, dict[str, Any]]:
    snapshots: dict[str, dict[str, Any]] = {}
    raw_snapshots = baseline.get("projectDocumentSnapshots")
    if isinstance(raw_snapshots, list):
        for raw_snapshot in raw_snapshots:
            snapshot = _coerce_project_document_snapshot(raw_snapshot)
            if snapshot is not None:
                snapshots[snapshot["id"]] = snapshot
    return snapshots


def _coerce_project_document_snapshot(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict) or not isinstance(value.get("id"), str):
        return None
    snapshot: dict[str, Any] = {"id": value["id"]}
    for key in ("title", "status"):
        candidate = value.get(key)
        if isinstance(candidate, str):
            snapshot[key] = candidate
    has_ocr = value.get("has_ocr")
    if isinstance(has_ocr, bool):
        snapshot["has_ocr"] = has_ocr
    for key in (
        "checksum_sha256",
        "source_pdf_sha256",
        "ocr_markdown_sha256",
        "ocr_blocks_sha256",
    ):
        candidate = value.get(key)
        if isinstance(candidate, str) or candidate is None:
            snapshot[key] = candidate
    return snapshot


def _coerce_project_document_context_item(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict) or not isinstance(value.get("id"), str):
        return None
    item: dict[str, Any] = {"id": value["id"]}
    for key in ("title", "status"):
        candidate = value.get(key)
        if isinstance(candidate, str):
            item[key] = candidate
    has_ocr = value.get("has_ocr")
    if isinstance(has_ocr, bool):
        item["has_ocr"] = has_ocr
    return item


def _project_document_snapshot_changed(
    baseline_snapshot: dict[str, Any],
    current_snapshot: ProjectDocumentSnapshot,
) -> bool:
    current = current_snapshot.as_metadata()
    for key in (
        "title",
        "status",
        "has_ocr",
        "checksum_sha256",
        "source_pdf_sha256",
        "ocr_markdown_sha256",
        "ocr_blocks_sha256",
    ):
        if key in baseline_snapshot and baseline_snapshot[key] != current[key]:
            return True
    return False


def _should_add_new_reading_position(
    *,
    page: CurrentPdfPageContext | None,
    baseline: PdfChatContextBaseline,
    latest_reading_position: CurrentPdfPageContext | None,
) -> bool:
    if page is None:
        return False
    page_key = current_page_context_key(page)
    if page_key == current_page_context_key(baseline.get("initialCurrentPdfPage")):
        return False
    return page_key != current_page_context_key(latest_reading_position)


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


def _require_latest_assistant_message(
    message: ChatMessage | None,
    message_id: UUID,
) -> ChatMessage:
    if message is None or UUID(str(message.id)) != message_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only the latest assistant response can be rerun.",
        )
    if message.role != ChatMessageRole.ai:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The target message is not an assistant response.",
        )
    return message


def _require_latest_human_message(
    target: ChatMessage | None,
    latest_human: ChatMessage | None,
    message_id: UUID,
) -> ChatMessage:
    if target is None or target.role != ChatMessageRole.human:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The target message is not a user message.",
        )
    if latest_human is None or UUID(str(latest_human.id)) != message_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only the latest user message can be edited.",
        )
    return target


def _edited_message_metadata(
    payload: ChatEditRequest,
    human_message: ChatMessage,
) -> ChatMessageMetadata | None:
    if "selection" not in payload.model_fields_set:
        return _coerce_chat_message_metadata(human_message.metadata_json)
    return _message_metadata_from_selection(payload.selection)


def _payload_selection_or_message_selection(
    payload: ChatRerunRequest,
    human_message: ChatMessage,
) -> SelectionInput | None:
    if "selection" in payload.model_fields_set:
        return _selection_without_debug_metrics(payload.selection)
    return _selection_without_debug_metrics(_message_selection(human_message))


def _current_pdf_for_turn(
    *,
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
    messages: Sequence[ChatMessage],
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
    messages: Sequence[ChatMessage],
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
    messages: Sequence[ChatMessage],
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
