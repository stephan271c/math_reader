"""Assemble PDF chat context and generated context drafts for each turn."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.events.registry import (
    GeneratedContextBuildInputs,
    build_generated_context_drafts,
)
from app.chat.context.generated_types import (
    FrozenGeneratedContextMessage,
    PersistableGeneratedContextMessageDraft,
)
from app.chat.context.project_documents import (
    latest_project_document_snapshots,
    project_document_context_diff,
    project_documents_from_turn,
)
from app.chat.context.selection_types import ChatSelectionSnapshot
from app.chat.context.types import (
    ChatContextBaselineInvalidError,
    PdfChatContextBaseline,
    PreparedPdfChatContext,
)
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.baseline import ensure_context_baseline
from app.chat.runs.current_pdf import (
    resolve_current_pdf_for_workspace,
    should_add_new_reading_position,
    should_preserve_or_add_replay_reading_position,
)
from app.chat.runs.document_loader import ProjectDocumentLoader
from app.chat.runs.mentioned_statements import mentioned_statements_for_current_pdf
from app.chat.runs.commands import (
    ChatEditCommand,
    ChatRegenerateCommand,
    ChatSubmitCommand,
)
from app.chat.thread_workspace_state import ThreadWorkspaceState


class RegenerationContextRepository(Protocol):
    async def list_frozen_generated_context_for_human_turn(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
    ) -> tuple[FrozenGeneratedContextMessage, ...]: ...

    async def get_latest_reading_position_context_through_human(
        self,
        *,
        thread_id: UUID,
        human_message,
    ) -> CurrentPdfContext | None: ...


@dataclass(frozen=True, slots=True)
class ResolvedTurnContext:
    """Complete turn context after current PDF, baseline, and drafts are resolved."""

    generated_context_drafts: tuple[PersistableGeneratedContextMessageDraft, ...]
    chat_context: PreparedPdfChatContext


@dataclass(frozen=True, slots=True)
class ResolvedRegenerationTurnContext:
    """A replay context whose prompt sidecars are frozen content projections."""

    generated_context_drafts: tuple[FrozenGeneratedContextMessage, ...]
    chat_context: PreparedPdfChatContext


def chat_context(
    *,
    project_id: UUID,
    selections: Sequence[ChatSelectionSnapshot],
    current_pdf: CurrentPdfContext,
    baseline: PdfChatContextBaseline,
    payload: ChatSubmitCommand | ChatRegenerateCommand | ChatEditCommand,
) -> PreparedPdfChatContext:
    """Build the model-visible context object stored with the prepared run."""

    return PreparedPdfChatContext(
        project_id=project_id,
        selections=selections,
        current_pdf=current_pdf,
        baseline=baseline,
        agent_runtime_override=payload.agent_runtime_override,
    )


async def resolve_new_turn_context(
    *,
    session: AsyncSession,
    repository: ChatRepository,
    thread: ChatThread,
    project_id: UUID,
    payload: ChatSubmitCommand,
    human_message_id: UUID,
    selections: Sequence[ChatSelectionSnapshot],
    document_loader: ProjectDocumentLoader,
    workspace_state: ThreadWorkspaceState,
) -> ResolvedTurnContext:
    """Build context for a new human turn from current thread/project state."""

    thread_id = thread.id
    resolved_current_pdf = await resolve_current_pdf_for_workspace(
        session=session,
        workspace_state=workspace_state,
        document_loader=document_loader,
    )
    baseline = await ensure_context_baseline(
        repository=repository,
        thread=thread,
        current_pdf=resolved_current_pdf.context,
        document_loader=document_loader,
    )
    known_document_snapshots = repository.get_thread_project_document_snapshot_ledger(
        thread
    )
    if known_document_snapshots is None:
        # Compatibility for pre-ledger threads: compact the historical rows once.
        # Every subsequent read transfers only O(P) latest document snapshots.
        historical_records = (
            await repository.list_project_document_generated_context_records(
                thread_id=thread_id,
            )
        )
        known_document_snapshots = tuple(
            latest_project_document_snapshots(
                baseline=baseline,
                generated_context_records=historical_records,
            ).values()
        )
        repository.set_thread_project_document_snapshot_ledger(
            thread,
            snapshots=known_document_snapshots,
        )
    current_document_snapshots = tuple(await document_loader.list())
    document_context_diff = project_document_context_diff(
        known_snapshots=known_document_snapshots,
        documents=current_document_snapshots,
    )
    mentioned_statements = await mentioned_statements_for_current_pdf(
        session=session,
        current_pdf=resolved_current_pdf,
        human_content=payload.message,
    )
    latest_reading_position = await repository.get_latest_reading_position_context(
        thread_id
    )
    repository.set_thread_project_document_snapshot_ledger(
        thread,
        snapshots=current_document_snapshots,
    )
    generated_context_drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selections=selections,
            current_pdf=resolved_current_pdf.context,
            include_reading_position=should_add_new_reading_position(
                current_pdf=resolved_current_pdf.context,
                baseline=baseline,
                latest_reading_position=latest_reading_position,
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
            selections=selections,
            current_pdf=resolved_current_pdf.context,
            baseline=baseline,
            payload=payload,
        ),
    )


async def resolve_replay_turn_context(
    *,
    session: AsyncSession,
    repository: ChatRepository,
    thread: ChatThread,
    project_id: UUID,
    payload: ChatEditCommand,
    human_message_id: UUID,
    source_turn_id: UUID,
    human_content: str,
    selections: Sequence[ChatSelectionSnapshot],
    document_loader: ProjectDocumentLoader,
    workspace_state: ThreadWorkspaceState,
) -> ResolvedTurnContext:
    """Rebuild context for an edit using persisted turn records as input."""

    persisted_context_records = (
        await repository.list_project_document_context_for_human_turn(
            thread_id=thread.id,
            human_message_id=human_message_id,
            turn_id=source_turn_id,
        )
    )
    resolved_current_pdf = await resolve_current_pdf_for_workspace(
        session=session,
        workspace_state=workspace_state,
        document_loader=document_loader,
    )
    baseline = await ensure_context_baseline(
        repository=repository,
        thread=thread,
        current_pdf=resolved_current_pdf.context,
        document_loader=document_loader,
    )
    if repository.get_thread_project_document_snapshot_ledger(thread) is None:
        historical_records = (
            await repository.list_project_document_generated_context_records(
                thread_id=thread.id,
            )
        )
        repository.set_thread_project_document_snapshot_ledger(
            thread,
            snapshots=tuple(
                latest_project_document_snapshots(
                    baseline=baseline,
                    generated_context_records=historical_records,
                ).values()
            ),
        )
    # Edits change user text, so statement mentions must be recomputed.
    mentioned_statements = await mentioned_statements_for_current_pdf(
        session=session,
        current_pdf=resolved_current_pdf,
        human_content=payload.message,
    )
    generated_context_drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selections=selections,
            current_pdf=resolved_current_pdf.context,
            include_reading_position=should_preserve_or_add_replay_reading_position(
                current_pdf=resolved_current_pdf.context,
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
            selections=selections,
            current_pdf=resolved_current_pdf.context,
            baseline=baseline,
            payload=payload,
        ),
    )


async def resolve_regeneration_turn_context(
    *,
    repository: RegenerationContextRepository,
    thread: ChatThread,
    project_id: UUID,
    payload: ChatRegenerateCommand,
    human_message,
    human_message_id: UUID,
    source_turn_id: UUID,
    selections: Sequence[ChatSelectionSnapshot],
) -> ResolvedRegenerationTurnContext:
    """Reuse only persisted safe prompt facts for one admitted human turn."""

    metadata = thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
    if "context_baseline" not in metadata:
        raise ChatContextBaselineInvalidError(
            "Persisted chat context baseline metadata is missing for regeneration."
        )
    baseline = PdfChatContextBaseline.from_metadata(metadata["context_baseline"])

    current_pdf = (
        await repository.get_latest_reading_position_context_through_human(
            thread_id=thread.id,
            human_message=human_message,
        )
        or baseline.initial_current_pdf
    )
    drafts = await repository.list_frozen_generated_context_for_human_turn(
        thread_id=thread.id,
        human_message_id=human_message_id,
        turn_id=source_turn_id,
    )
    return ResolvedRegenerationTurnContext(
        generated_context_drafts=drafts,
        chat_context=chat_context(
            project_id=project_id,
            selections=selections,
            current_pdf=current_pdf,
            baseline=baseline,
            payload=payload,
        ),
    )
