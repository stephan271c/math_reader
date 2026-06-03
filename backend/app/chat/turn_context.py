from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeGuard, cast
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context_types import (
    CurrentPdfPageContext,
    PdfChatContext,
    PdfChatContextBaseline,
)
from app.chat.exceptions import ChatCurrentPageInvalidError
from app.chat.generated_context import (
    CurrentPdfContext,
    GeneratedContextMessageDraft,
    build_turn_generated_context,
)
from app.chat.generated_context_records import (
    GeneratedContextRecord,
    current_pdf_record_from_context_message,
    generated_context_human_message_id,
)
from app.chat.project_document_context import (
    build_project_documents_context,
    project_document_snapshot_context,
    project_documents_added,
    project_documents_changed,
    project_documents_from_turn,
)
from app.chat.agent.page_context import (
    current_page_context_key,
    resolve_current_page_context,
)
from app.chat.models import ChatMessage, ChatThread
from app.chat.project_document_context_types import ProjectDocumentsContext
from app.chat.schemas import ChatEditRequest, ChatRerunRequest, ChatRunRequest
from app.chat.selection_types import SelectionInput
from app.projects.repository import ProjectDocumentSnapshot, ProjectsRepository
from app.statement_index.mentions import resolve_mentioned_statement_context
from app.statement_index.types import MentionedStatementContext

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
    async def get_latest_reading_position_context(
        self,
        thread_id: UUID,
    ) -> CurrentPdfContext | None: ...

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
    generated_context_drafts: tuple[GeneratedContextMessageDraft, ...]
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


async def mentioned_statements_for_current_pdf(
    *,
    session: AsyncSession,
    current_pdf: CurrentPdfContext,
    document_loader: ProjectDocumentLoader,
    human_content: str,
) -> tuple[MentionedStatementContext, ...]:
    document_id = await _current_project_document_id(
        current_pdf,
        document_loader=document_loader,
    )
    if document_id is None:
        return ()
    return await resolve_mentioned_statement_context(
        session=session,
        document_id=document_id,
        text=human_content,
    )


def mentioned_statements_from_turn(
    messages: Sequence[ChatMessage],
    human_message_id: UUID,
) -> tuple[MentionedStatementContext, ...]:
    for message in messages:
        record = GeneratedContextRecord.from_message(message)
        if (
            record is None
            or record.human_message_id != human_message_id
            or record.event != "mentioned_statements"
        ):
            continue
        statements = _coerce_mentioned_statements(
            record.payload.get("mentioned_statements")
        )
        if statements:
            return statements
    return ()


def _coerce_mentioned_statements(
    value: object,
) -> tuple[MentionedStatementContext, ...]:
    if not isinstance(value, list):
        return ()
    statements: list[MentionedStatementContext] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        statement = _coerce_mentioned_statement(item)
        if statement is not None:
            statements.append(statement)
    return tuple(statements)


def _coerce_mentioned_statement(
    value: dict[str, object],
) -> MentionedStatementContext | None:
    document_id = value.get("document_id")
    document_title = value.get("document_title")
    statement_index = value.get("statement_index")
    name = value.get("name")
    if (
        not isinstance(document_id, str)
        or not isinstance(document_title, str)
        or not _is_strict_int(statement_index)
        or not isinstance(name, str)
    ):
        return None
    return {
        "document_id": document_id,
        "document_title": document_title,
        "statement_index": statement_index,
        "name": name,
        "reference_names": _coerce_string_list(value.get("reference_names")),
        "used_by_names": _coerce_string_list(value.get("used_by_names")),
        "markdown_start_line": _optional_int(value.get("markdown_start_line")),
        "markdown_end_line": _optional_int(value.get("markdown_end_line")),
        "proof_markdown_start_line": _optional_int(
            value.get("proof_markdown_start_line")
        ),
        "proof_markdown_end_line": _optional_int(value.get("proof_markdown_end_line")),
    }


def _coerce_string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _optional_int(value: object) -> int | None:
    return value if _is_strict_int(value) else None


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


async def _current_project_document_id(
    current_pdf: CurrentPdfContext,
    *,
    document_loader: ProjectDocumentLoader,
) -> UUID | None:
    raw_document_id = current_pdf.document_id
    if not raw_document_id:
        return None
    try:
        document_id = UUID(raw_document_id)
    except (TypeError, ValueError):
        return None
    documents = await document_loader.list()
    if not any(document.id == str(document_id) for document in documents):
        return None
    return document_id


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
    current_pdf = await effective_current_pdf_for_payload(
        session=session,
        project_id=project_id,
        thread=thread,
        payload=payload,
        document_loader=document_loader,
    )
    current_page = current_pdf.page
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
    mentioned_statements = await mentioned_statements_for_current_pdf(
        session=session,
        current_pdf=current_pdf,
        document_loader=document_loader,
        human_content=payload.message,
    )
    generated_context_drafts = build_turn_generated_context(
        selection=selection,
        current_pdf=current_pdf,
        include_reading_position=should_add_new_reading_position(
            current_pdf=current_pdf,
            baseline=baseline,
            latest_reading_position=await repository.get_latest_reading_position_context(
                thread_id
            ),
        ),
        project_documents_added=added_documents,
        project_documents_changed=changed_documents,
        mentioned_statements=mentioned_statements,
    )
    return ResolvedTurnContext(
        selection=selection,
        current_pdf=current_pdf,
        current_page=current_page,
        baseline=baseline,
        project_documents=project_documents,
        generated_context_drafts=generated_context_drafts,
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
    human_content: str,
    selection: SelectionInput | None,
    document_loader: ProjectDocumentLoader,
) -> ResolvedTurnContext:
    persisted_context_messages = (
        await repository.list_generated_context_messages_for_human(
            thread_id=UUID(str(thread.id)),
            human_message_id=human_message_id,
        )
    )
    current_pdf = await effective_current_pdf_for_payload(
        session=session,
        project_id=project_id,
        thread=thread,
        payload=payload,
        document_loader=document_loader,
        fallback=current_pdf_from_existing_context(
            persisted_context_messages,
            human_message_id,
        ),
    )
    current_page = current_pdf.page
    baseline = await ensure_context_baseline(
        thread=thread,
        current_pdf=current_pdf,
        current_page=current_page,
        document_loader=document_loader,
    )
    selection = selection_with_trusted_document_title(selection, baseline)
    project_documents = baseline.get("projectDocuments")
    if isinstance(payload, ChatEditRequest):
        mentioned_statements = await mentioned_statements_for_current_pdf(
            session=session,
            current_pdf=current_pdf,
            document_loader=document_loader,
            human_content=payload.message,
        )
    else:
        mentioned_statements = mentioned_statements_from_turn(
            persisted_context_messages,
            human_message_id,
        )
    generated_context_drafts = build_turn_generated_context(
        selection=selection,
        current_pdf=current_pdf,
        include_reading_position=should_preserve_or_add_replay_reading_position(
            current_pdf=current_pdf,
            baseline=baseline,
        ),
        project_documents_added=project_documents_from_turn(
            persisted_context_messages,
            human_message_id,
            event="project_document_added",
        ),
        project_documents_changed=project_documents_from_turn(
            persisted_context_messages,
            human_message_id,
            event="project_document_changed",
        ),
        mentioned_statements=mentioned_statements,
    )
    return ResolvedTurnContext(
        selection=selection,
        current_pdf=current_pdf,
        current_page=current_page,
        baseline=baseline,
        project_documents=project_documents,
        generated_context_drafts=generated_context_drafts,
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
            project_document_snapshot_context(document) for document in documents
        ],
        "initialCurrentPdfName": current_pdf.name,
        "initialCurrentPdfDocumentId": current_pdf.document_id,
        "initialCurrentPdfPage": current_page,
    }
    thread.metadata_json = {**metadata, "context_baseline": baseline}
    await document_loader.session.flush()
    return baseline


def current_pdf_state_from_thread(thread: ChatThread) -> CurrentPdfContext | None:
    metadata = thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
    state = metadata.get("current_pdf_state")
    if not isinstance(state, dict):
        return None
    name = state.get("name")
    document_id = state.get("document_id")
    page = _coerce_current_pdf_page(state.get("page"))
    return CurrentPdfContext(
        name=name if isinstance(name, str) else None,
        document_id=document_id if isinstance(document_id, str) else None,
        page=page,
    )


async def effective_current_pdf_for_payload(
    *,
    session: AsyncSession,
    project_id: UUID,
    thread: ChatThread,
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
    document_loader: ProjectDocumentLoader,
    fallback: CurrentPdfContext | None = None,
) -> CurrentPdfContext:
    previous = current_pdf_state_from_thread(thread) or fallback or CurrentPdfContext()
    current_page = previous.page
    fields = payload.model_fields_set

    if "currentPdfPage" in fields:
        current_page = await current_page_from_payload(
            session=session,
            project_id=project_id,
            payload=payload,
            document_loader=document_loader,
        )

    name = previous.name
    if "currentPdfName" in fields:
        name = payload.currentPdfName

    document_id = previous.document_id
    if "currentPdfDocumentId" in fields:
        document_id = payload.currentPdfDocumentId

    if current_page is not None:
        if not document_id:
            document_id = current_page["document_id"]
        elif current_page.get("document_id") != document_id:
            current_page = None
    elif "currentPdfDocumentId" in fields and document_id is None:
        current_page = None

    if (
        "currentPdfDocumentId" in fields
        and document_id is not None
        and current_page is not None
        and current_page.get("document_id") != document_id
    ):
        current_page = None

    effective = CurrentPdfContext(name=name, document_id=document_id, page=current_page)
    persist_current_pdf_state_if_changed(thread=thread, current_pdf=effective)
    return effective


def persist_current_pdf_state_if_changed(
    *,
    thread: ChatThread,
    current_pdf: CurrentPdfContext,
) -> None:
    metadata = thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
    state = current_pdf_state_to_metadata(current_pdf)
    if metadata.get("current_pdf_state") == state:
        return
    thread.metadata_json = {**metadata, "current_pdf_state": state}


def current_pdf_state_to_metadata(
    current_pdf: CurrentPdfContext,
) -> dict[str, Any]:
    return {
        "name": current_pdf.name,
        "document_id": current_pdf.document_id,
        "page": dict(current_pdf.page) if current_pdf.page is not None else None,
    }


def _coerce_current_pdf_page(value: object) -> CurrentPdfPageContext | None:
    if not isinstance(value, dict):
        return None
    document_id = value.get("document_id")
    page_index = value.get("page_index")
    page_number = value.get("page_number")
    if (
        not isinstance(document_id, str)
        or not isinstance(page_index, int)
        or not isinstance(page_number, int)
    ):
        return None
    page: CurrentPdfPageContext = {
        "document_id": document_id,
        "page_index": page_index,
        "page_number": page_number,
    }
    for key in (
        "markdown_start_line",
        "markdown_end_line",
        "mapping_method",
        "confidence",
    ):
        page[key] = value.get(key)
    return page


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


def should_add_new_reading_position(
    *,
    current_pdf: CurrentPdfContext,
    baseline: PdfChatContextBaseline,
    latest_reading_position: CurrentPdfContext | None,
) -> bool:
    current_key = current_pdf_context_key(current_pdf)
    if current_key == empty_current_pdf_context_key():
        return False
    if current_key == baseline_current_pdf_context_key(baseline):
        return False
    return current_key != current_pdf_context_key(latest_reading_position)


def should_preserve_or_add_replay_reading_position(
    *,
    current_pdf: CurrentPdfContext,
    baseline: PdfChatContextBaseline,
) -> bool:
    current_key = current_pdf_context_key(current_pdf)
    if current_key == empty_current_pdf_context_key():
        return False
    return current_key != baseline_current_pdf_context_key(baseline)


CurrentPdfContextKey = tuple[
    str | None,
    str | None,
    tuple[str | None, int | None, int | None, int | None, str | None],
]


def empty_current_pdf_context_key() -> CurrentPdfContextKey:
    return (None, None, current_page_context_key(None))


def baseline_current_pdf_context_key(
    baseline: PdfChatContextBaseline,
) -> CurrentPdfContextKey:
    initial_page = baseline.get("initialCurrentPdfPage")
    document_id = baseline.get("initialCurrentPdfDocumentId")
    if document_id is None and initial_page is not None:
        document_id = initial_page.get("document_id")
    return (
        baseline.get("initialCurrentPdfName"),
        document_id,
        current_page_context_key(initial_page),
    )


def current_pdf_context_key(
    current_pdf: CurrentPdfContext | None,
) -> CurrentPdfContextKey:
    if current_pdf is None:
        return empty_current_pdf_context_key()
    return (
        current_pdf.name,
        current_pdf.document_id,
        current_page_context_key(current_pdf.page),
    )


def current_pdf_from_existing_context(
    messages: Sequence[ChatMessage],
    human_message_id: UUID,
) -> CurrentPdfContext | None:
    human_message_id_text = str(human_message_id)
    for message in messages:
        if generated_context_human_message_id(message) != human_message_id_text:
            continue
        current_pdf = current_pdf_record_from_context_message(message)
        if current_pdf is not None:
            return CurrentPdfContext(
                name=current_pdf.name,
                document_id=current_pdf.document_id,
                page=current_pdf.page,
            )
    return None
