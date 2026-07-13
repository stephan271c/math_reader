"""Assemble PDF chat context and generated context drafts for each turn."""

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
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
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
from app.chat.models import ChatThread
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.runs.baseline import (
    ensure_context_baseline,
    pdf_chat_context_baseline_from_metadata,
    selection_with_trusted_document_title,
)
from app.chat.runs.current_pdf import (
    current_pdf_from_existing_context,
    resolve_and_persist_current_pdf_for_payload,
    should_add_new_reading_position,
    should_preserve_or_add_replay_reading_position,
)
from app.chat.runs.document_loader import ProjectDocumentLoader
from app.chat.runs.mentioned_statements import mentioned_statements_for_current_pdf
from app.chat.schemas import ChatEditRequest, ChatRegenerateRequest, ChatRunRequest


class NewContextRepository(Protocol):
    async def get_latest_reading_position_context(
        self,
        thread_id: UUID,
    ) -> CurrentPdfContext | None: ...

    async def list_project_document_generated_context_records(
        self,
        *,
        thread_id: UUID,
    ) -> list[GeneratedContextRecord]: ...


class ReplayContextRepository(Protocol):
    async def list_generated_context_records_for_human_turn(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
    ) -> list[GeneratedContextRecord]: ...


class RegenerationContextRepository(Protocol):
    async def list_generated_context_drafts_for_human_turn(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
    ) -> tuple[GeneratedContextMessageDraft, ...]: ...

    async def get_latest_reading_position_context_through_human(
        self,
        *,
        thread_id: UUID,
        human_message,
    ) -> CurrentPdfContext | None: ...


@dataclass(frozen=True, slots=True)
class ResolvedTurnContext:
    """Complete turn context after current PDF, baseline, and drafts are resolved."""

    generated_context_drafts: tuple[GeneratedContextMessageDraft, ...]
    chat_context: PdfChatContext


def chat_context(
    *,
    project_id: UUID,
    selection: SelectionInput | None,
    current_pdf: CurrentPdfContext,
    current_page: CurrentPdfPageContext | None,
    baseline: PdfChatContextBaseline,
    payload: ChatRunRequest | ChatRegenerateRequest | ChatEditRequest,
) -> PdfChatContext:
    """Build the model-visible context object stored with the prepared run."""

    return {
        "project_id": str(project_id),
        "selection": selection,
        "currentPdfName": current_pdf.name,
        "currentPdfDocumentId": current_pdf.document_id,
        "currentPdfPage": current_page,
        "contextBaseline": baseline.to_metadata(),
        **AgentRuntimeOverride.from_payload(payload).to_chat_context_fields(),
    }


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
    """Build context for a new human turn from current thread/project state."""

    thread_id = UUID(str(thread.id))
    current_pdf = await resolve_and_persist_current_pdf_for_payload(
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
    project_document_context_records = (
        await repository.list_project_document_generated_context_records(
            thread_id=thread_id,
        )
    )
    document_context_diff = await project_document_context_diff(
        baseline=baseline,
        generated_context_records=project_document_context_records,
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
        generated_context_drafts=generated_context_drafts,
        chat_context=chat_context(
            project_id=project_id,
            selection=selection,
            current_pdf=current_pdf,
            current_page=current_page,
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
    payload: ChatEditRequest,
    human_message_id: UUID,
    source_turn_id: UUID,
    human_content: str,
    selection: SelectionInput | None,
    document_loader: ProjectDocumentLoader,
) -> ResolvedTurnContext:
    """Rebuild context for an edit using persisted turn records as input."""

    persisted_context_records = (
        await repository.list_generated_context_records_for_human_turn(
            thread_id=UUID(str(thread.id)),
            human_message_id=human_message_id,
            turn_id=source_turn_id,
        )
    )
    current_pdf = await resolve_and_persist_current_pdf_for_payload(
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
    # Edits change user text, so statement mentions must be recomputed.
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
        generated_context_drafts=generated_context_drafts,
        chat_context=chat_context(
            project_id=project_id,
            selection=selection,
            current_pdf=current_pdf,
            current_page=current_page,
            baseline=baseline,
            payload=payload,
        ),
    )


async def resolve_regeneration_turn_context(
    *,
    repository: RegenerationContextRepository,
    thread: ChatThread,
    project_id: UUID,
    payload: ChatRegenerateRequest,
    human_message,
    human_message_id: UUID,
    source_turn_id: UUID,
    selection: SelectionInput | None,
) -> ResolvedTurnContext:
    """Reuse only persisted safe prompt facts for one admitted human turn."""

    metadata = thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
    baseline = pdf_chat_context_baseline_from_metadata(metadata.get("context_baseline"))
    if baseline is None:
        raise RuntimeError("Persisted chat context baseline metadata is invalid.")

    current_pdf = await repository.get_latest_reading_position_context_through_human(
        thread_id=UUID(str(thread.id)),
        human_message=human_message,
    ) or CurrentPdfContext(
        name=baseline.initial_current_pdf_name,
        document_id=baseline.initial_current_pdf_document_id,
        page=baseline.initial_current_pdf_page,
    )
    selection = selection_with_trusted_document_title(selection, baseline)
    drafts = await repository.list_generated_context_drafts_for_human_turn(
        thread_id=UUID(str(thread.id)),
        human_message_id=human_message_id,
        turn_id=source_turn_id,
    )
    return ResolvedTurnContext(
        generated_context_drafts=drafts,
        chat_context=chat_context(
            project_id=project_id,
            selection=selection,
            current_pdf=current_pdf,
            current_page=current_pdf.page,
            baseline=baseline,
            payload=payload,
        ),
    )
