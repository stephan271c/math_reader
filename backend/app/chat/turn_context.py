from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.exceptions import ChatCurrentPageInvalidError
from app.chat.agent.context_rendering import build_project_documents_context
from app.chat.agent.generated_context import (
    CurrentPdfContext,
    GeneratedContextMessageDraft,
    build_turn_generated_context,
    context_event,
    current_pdf_page_from_context_message,
    current_pdf_from_context_message,
)
from app.chat.agent.page_context import (
    current_page_context_key,
    resolve_current_page_context,
)
from app.chat.agent.types import (
    CurrentPdfPageContext,
    PdfChatContext,
    PdfChatContextBaseline,
    ProjectDocumentsContext,
    SelectionInput,
)
from app.chat.agent.project_document_context import (
    project_documents_added,
    project_documents_changed,
    project_documents_from_turn,
)
from app.chat.models import ChatMessage, ChatThread
from app.chat.schemas import ChatEditRequest, ChatRerunRequest, ChatRunRequest
from app.projects.repository import ProjectDocumentSnapshot, ProjectsRepository

MAX_SELECTION_DOCUMENT_TITLE_CHARS = 255


class ProjectDocumentLoader(Protocol):
    session: AsyncSession

    async def list(self) -> list[ProjectDocumentSnapshot]: ...


@dataclass(slots=True)
class CachedProjectDocumentLoader:
    session: AsyncSession
    project_id: UUID
    _documents: list[ProjectDocumentSnapshot] | None = None

    async def list(self) -> list[ProjectDocumentSnapshot]:
        if self._documents is None:
            self._documents = await ProjectsRepository(
                self.session
            ).list_document_snapshots(self.project_id)
        return self._documents


class NewContextRepository(Protocol):
    async def get_latest_reading_position_context_page(
        self,
        thread_id: UUID,
    ) -> CurrentPdfPageContext | None: ...

    async def list_prior_generated_document_context_messages(
        self,
        *,
        thread_id: UUID,
        exclude_human_id: UUID,
    ) -> list[ChatMessage]: ...


class ReplayContextRepository(Protocol):
    async def list_generated_context_messages_for_human(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
    ) -> list[ChatMessage]: ...


@dataclass(frozen=True, slots=True)
class ResolvedTurnContext:
    selection: SelectionInput | None
    current_pdf: CurrentPdfContext
    current_page: CurrentPdfPageContext | None
    baseline: PdfChatContextBaseline
    project_documents: ProjectDocumentsContext | None
    context_messages: tuple[GeneratedContextMessageDraft, ...]
    chat_context: PdfChatContext


def chat_context(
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


def _normalize_selection_document_title(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    title = " ".join(value.split())
    if not title:
        return None
    return title[:MAX_SELECTION_DOCUMENT_TITLE_CHARS]


def _trusted_selection_document_title(
    selection: SelectionInput,
    baseline: PdfChatContextBaseline,
) -> str | None:
    snapshots = baseline.get("projectDocumentSnapshots")
    if not isinstance(snapshots, list):
        return None
    for snapshot in snapshots:
        if not isinstance(snapshot, dict):
            continue
        if snapshot.get("id") == selection["document_id"]:
            return _normalize_selection_document_title(snapshot.get("title"))
    return None


def selection_with_trusted_document_title(
    selection: SelectionInput | None,
    baseline: PdfChatContextBaseline,
) -> SelectionInput | None:
    if selection is None:
        return None
    document_title = _trusted_selection_document_title(
        selection,
        baseline,
    ) or _normalize_selection_document_title(selection.get("document_title"))
    enriched = dict(selection)
    if document_title is None:
        enriched.pop("document_title", None)
    else:
        enriched["document_title"] = document_title
    return cast(SelectionInput, enriched)


async def resolve_new_turn_context(
    *,
    session: AsyncSession,
    repository: NewContextRepository,
    thread: ChatThread,
    project_id: UUID,
    payload: ChatRunRequest,
    human_message_id: UUID,
    selection: SelectionInput | None,
    document_loader: ProjectDocumentLoader,
) -> ResolvedTurnContext:
    thread_id = UUID(str(thread.id))
    current_pdf = current_pdf_from_payload(payload)
    current_page = await current_page_from_payload(
        session=session,
        project_id=project_id,
        payload=payload,
        document_loader=document_loader,
    )
    current_pdf = current_pdf_with_page(current_pdf, current_page)
    baseline = await ensure_context_baseline(
        thread=thread,
        current_pdf=current_pdf,
        current_page=current_page,
        document_loader=document_loader,
    )
    selection = selection_with_trusted_document_title(selection, baseline)
    project_documents = baseline.get("projectDocuments")
    prior_document_context_messages = (
        await repository.list_prior_generated_document_context_messages(
            thread_id=thread_id,
            exclude_human_id=human_message_id,
        )
    )
    added_documents = await project_documents_added(
        baseline=baseline,
        messages=prior_document_context_messages,
        human_message_id=human_message_id,
        document_loader=document_loader,
    )
    changed_documents = await project_documents_changed(
        baseline=baseline,
        messages=prior_document_context_messages,
        human_message_id=human_message_id,
        document_loader=document_loader,
    )
    context_messages = build_turn_generated_context(
        human_message_id=human_message_id,
        selection=selection,
        current_pdf=current_pdf,
        include_reading_position=should_add_new_reading_position(
            page=current_page,
            baseline=baseline,
            latest_reading_position=await repository.get_latest_reading_position_context_page(
                thread_id
            ),
        ),
        project_documents_added=added_documents,
        project_documents_changed=changed_documents,
    )
    return ResolvedTurnContext(
        selection=selection,
        current_pdf=current_pdf,
        current_page=current_page,
        baseline=baseline,
        project_documents=project_documents,
        context_messages=context_messages,
        chat_context=chat_context(
            project_id=project_id,
            selection=selection,
            current_pdf=current_pdf,
            current_page=current_page,
            project_documents=project_documents,
            baseline=baseline,
            payload=payload,
        ),
    )


async def resolve_replay_turn_context(
    *,
    session: AsyncSession,
    repository: ReplayContextRepository,
    thread: ChatThread,
    project_id: UUID,
    payload: ChatRerunRequest | ChatEditRequest,
    human_message_id: UUID,
    selection: SelectionInput | None,
    document_loader: ProjectDocumentLoader,
) -> ResolvedTurnContext:
    existing_context_messages = (
        await repository.list_generated_context_messages_for_human(
            thread_id=UUID(str(thread.id)),
            human_message_id=human_message_id,
        )
    )
    current_pdf = current_pdf_for_turn(
        payload=payload,
        messages=existing_context_messages,
        human_message_id=human_message_id,
    )
    current_page = await current_page_for_turn(
        session=session,
        project_id=project_id,
        payload=payload,
        messages=existing_context_messages,
        human_message_id=human_message_id,
        document_loader=document_loader,
    )
    current_pdf = current_pdf_with_page(current_pdf, current_page)
    baseline = await ensure_context_baseline(
        thread=thread,
        current_pdf=current_pdf,
        current_page=current_page,
        document_loader=document_loader,
    )
    selection = selection_with_trusted_document_title(selection, baseline)
    project_documents = baseline.get("projectDocuments")
    context_messages = build_turn_generated_context(
        human_message_id=human_message_id,
        selection=selection,
        current_pdf=current_pdf,
        include_reading_position=should_preserve_or_add_replay_reading_position(
            page=current_page,
            baseline=baseline,
        ),
        project_documents_added=project_documents_from_turn(
            existing_context_messages,
            human_message_id,
            event="project_document_added",
        ),
        project_documents_changed=project_documents_from_turn(
            existing_context_messages,
            human_message_id,
            event="project_document_changed",
        ),
    )
    return ResolvedTurnContext(
        selection=selection,
        current_pdf=current_pdf,
        current_page=current_page,
        baseline=baseline,
        project_documents=project_documents,
        context_messages=context_messages,
        chat_context=chat_context(
            project_id=project_id,
            selection=selection,
            current_pdf=current_pdf,
            current_page=current_page,
            project_documents=project_documents,
            baseline=baseline,
            payload=payload,
        ),
    )


async def ensure_context_baseline(
    *,
    thread: ChatThread,
    current_pdf: CurrentPdfContext,
    current_page: CurrentPdfPageContext | None,
    document_loader: ProjectDocumentLoader,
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


async def current_page_from_payload(
    *,
    session: AsyncSession,
    project_id: UUID,
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
    document_loader: ProjectDocumentLoader,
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
        raise ChatCurrentPageInvalidError(details={"reason": str(exc)}) from exc


async def current_page_for_turn(
    *,
    session: AsyncSession,
    project_id: UUID,
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
    messages: Sequence[ChatMessage],
    human_message_id: UUID,
    document_loader: ProjectDocumentLoader,
) -> CurrentPdfPageContext | None:
    if "currentPdfPage" in payload.model_fields_set:
        return await current_page_from_payload(
            session=session,
            project_id=project_id,
            payload=payload,
            document_loader=document_loader,
        )
    return current_page_from_existing_context(messages, human_message_id)


def current_pdf_with_page(
    current_pdf: CurrentPdfContext,
    current_page: CurrentPdfPageContext | None,
) -> CurrentPdfContext:
    return CurrentPdfContext(
        name=current_pdf.name,
        document_id=current_pdf.document_id
        or (current_page["document_id"] if current_page else None),
        page=current_page,
    )


def should_add_new_reading_position(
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


def should_preserve_or_add_replay_reading_position(
    *,
    page: CurrentPdfPageContext | None,
    baseline: PdfChatContextBaseline,
) -> bool:
    if page is None:
        return False
    return current_page_context_key(page) != current_page_context_key(
        baseline.get("initialCurrentPdfPage")
    )


def current_pdf_for_turn(
    *,
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
    messages: Sequence[ChatMessage],
    human_message_id: UUID,
) -> CurrentPdfContext:
    if payload_sets_current_pdf(payload):
        return current_pdf_from_payload(payload)
    current_pdf = current_pdf_from_existing_context(messages, human_message_id)
    if current_pdf is not None:
        return current_pdf
    return current_pdf_from_payload(payload)


def current_pdf_from_payload(
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
) -> CurrentPdfContext:
    return CurrentPdfContext(
        name=payload.currentPdfName,
        document_id=payload.currentPdfDocumentId,
    )


def payload_sets_current_pdf(
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
) -> bool:
    return (
        "currentPdfName" in payload.model_fields_set
        or "currentPdfDocumentId" in payload.model_fields_set
    )


def current_pdf_from_existing_context(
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


def current_page_from_existing_context(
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
