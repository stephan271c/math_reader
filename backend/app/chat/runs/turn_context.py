from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.events.registry import (
    GeneratedContextBuildInputs,
    build_generated_context_drafts,
)
from app.chat.context.generated_records import (
    GeneratedContextRecord,
    generated_context_records_from_messages,
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.project_document_context_types import ProjectDocumentsContext
from app.chat.context.project_documents import (
    project_document_context_diff,
    project_documents_from_turn,
)
from app.chat.context.selection_types import SelectionInput
from app.chat.context.types import (
    CurrentPdfPageContext,
    PdfChatContext,
    PdfChatContextBaseline,
)
from app.chat.models import ChatMessage, ChatThread
from app.chat.runs.baseline import (
    ensure_context_baseline,
    selection_with_trusted_document_title,
)
from app.chat.runs.current_pdf import (
    current_pdf_from_existing_context,
    effective_current_pdf_for_payload,
    should_add_new_reading_position,
    should_preserve_or_add_replay_reading_position,
)
from app.chat.runs.document_loader import ProjectDocumentLoader
from app.chat.runs.mentioned_statements import (
    mentioned_statements_for_current_pdf,
    mentioned_statements_from_turn,
)
from app.chat.schemas import ChatEditRequest, ChatRerunRequest, ChatRunRequest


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
    async def list_generated_context_records_for_human(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
    ) -> list[GeneratedContextRecord]: ...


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
    prior_document_context_records = generated_context_records_from_messages(
        prior_document_context_messages
    )
    document_context_diff = await project_document_context_diff(
        baseline=baseline,
        generated_context_records=prior_document_context_records,
        human_message_id=human_message_id,
        document_loader=document_loader,
    )
    mentioned_statements = await mentioned_statements_for_current_pdf(
        session=session,
        current_pdf=current_pdf,
        document_loader=document_loader,
        human_content=payload.message,
    )
    generated_context_drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selection=selection,
            current_pdf=current_pdf,
            include_reading_position=should_add_new_reading_position(
                current_pdf=current_pdf,
                baseline=baseline,
                latest_reading_position=await repository.get_latest_reading_position_context(
                    thread_id
                ),
            ),
            project_documents_added=document_context_diff.added,
            project_documents_changed=document_context_diff.changed,
            mentioned_statements=mentioned_statements,
        )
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
    persisted_context_records = (
        await repository.list_generated_context_records_for_human(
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
            persisted_context_records,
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
            persisted_context_records,
            human_message_id,
        )
    generated_context_drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selection=selection,
            current_pdf=current_pdf,
            include_reading_position=should_preserve_or_add_replay_reading_position(
                current_pdf=current_pdf,
                baseline=baseline,
            ),
            project_documents_added=project_documents_from_turn(
                persisted_context_records,
                human_message_id,
                event="project_document_added",
            ),
            project_documents_changed=project_documents_from_turn(
                persisted_context_records,
                human_message_id,
                event="project_document_changed",
            ),
            mentioned_statements=mentioned_statements,
        )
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
