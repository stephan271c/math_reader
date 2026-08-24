"""Assemble PDF chat context and generated context drafts for each turn."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.checkpoint_context import (
    CheckpointContextFacts,
    CheckpointContextResult,
    CheckpointContextState,
)
from app.chat.context.project_documents import project_document_context_diff
from app.chat.context.selection_types import ChatSelection
from app.chat.context.turn_context_snapshot import (
    TurnContextBuildInputs,
    TurnContextMessage,
    build_turn_context_messages,
)
from app.chat.context.types import PdfChatContextBaseline, PreparedPdfChatContext
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.current_pdf import resolve_current_pdf_for_workspace
from app.chat.runs.document_loader import ProjectDocumentLoader
from app.chat.runs.mentioned_statements import mentioned_statements_for_current_pdf
from app.chat.runs.commands import (
    ChatEditCommand,
    ChatRegenerateCommand,
    ChatSubmitCommand,
)
from app.chat.thread_workspace_state import ThreadWorkspaceState


@dataclass(frozen=True, slots=True)
class ResolvedTurnContext:
    """Complete turn context after current PDF, baseline, and drafts are resolved."""

    generated_context_drafts: tuple[TurnContextMessage, ...]
    chat_context: PreparedPdfChatContext
    checkpoint_context_facts: CheckpointContextFacts | None = None


@dataclass(frozen=True, slots=True)
class ResolvedRegenerationTurnContext:
    """A replay context whose prompt sidecars are frozen content projections."""

    generated_context_drafts: tuple[TurnContextMessage, ...]
    chat_context: PreparedPdfChatContext


def chat_context(
    *,
    project_id: UUID,
    current_pdf: CurrentPdfContext,
    baseline: PdfChatContextBaseline,
    payload: ChatSubmitCommand | ChatRegenerateCommand | ChatEditCommand,
) -> PreparedPdfChatContext:
    """Build the model-visible context object stored with the prepared run."""

    return PreparedPdfChatContext(
        project_id=project_id,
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
    selections: Sequence[ChatSelection],
    document_loader: ProjectDocumentLoader,
    workspace_state: ThreadWorkspaceState,
    prior_checkpoint_context: CheckpointContextResult,
    is_initial_turn: bool,
) -> ResolvedTurnContext:
    """Build context for a new human turn from current thread/project state."""

    if is_initial_turn != (
        prior_checkpoint_context.state is CheckpointContextState.NEW_THREAD
    ):
        raise ValueError("initial turn does not match checkpoint context state")
    resolved_current_pdf = await resolve_current_pdf_for_workspace(
        session=session,
        workspace_state=workspace_state,
        document_loader=document_loader,
    )
    mentioned_statements = await mentioned_statements_for_current_pdf(
        session=session,
        current_pdf=resolved_current_pdf,
        human_content=payload.message,
    )
    current_document_snapshots = tuple(await document_loader.list())
    checkpoint_facts = prior_checkpoint_context.facts
    requires_compatibility_resync = (
        prior_checkpoint_context.state is CheckpointContextState.PRE_SIDECAR
    )
    baseline = PdfChatContextBaseline(
        project_document_snapshots=(
            current_document_snapshots
            if checkpoint_facts is None
            else checkpoint_facts.initial_document_snapshots
        ),
        initial_current_pdf=(
            resolved_current_pdf.context
            if checkpoint_facts is None
            else checkpoint_facts.initial_current_pdf
        ),
    )
    known_document_snapshots = (
        ()
        if requires_compatibility_resync
        else (
            current_document_snapshots
            if checkpoint_facts is None
            else checkpoint_facts.latest_document_snapshots
        )
    )
    document_context_diff = project_document_context_diff(
        known_snapshots=known_document_snapshots,
        documents=current_document_snapshots,
    )
    latest_reading_position = (
        None if checkpoint_facts is None else checkpoint_facts.latest_reading_position
    )
    include_reading_position = should_include_checkpoint_reading_position(
        is_initial_turn=is_initial_turn,
        current_pdf=resolved_current_pdf.context,
        latest_reading_position=latest_reading_position,
    )
    build_inputs = TurnContextBuildInputs(
        selections=selections,
        current_pdf=resolved_current_pdf.context,
        include_reading_position=include_reading_position,
        project_documents_added=document_context_diff.added,
        project_documents_changed=document_context_diff.changed,
        mentioned_statements=mentioned_statements,
    )
    generated_context_drafts = build_turn_context_messages(build_inputs)
    checkpoint_context_facts = CheckpointContextFacts(
        initial_current_pdf=baseline.initial_current_pdf,
        initial_document_snapshots=baseline.project_document_snapshots,
        latest_document_snapshots=current_document_snapshots,
        latest_reading_position=(
            resolved_current_pdf.context
            if is_initial_turn or include_reading_position
            else latest_reading_position
        ),
    )
    return ResolvedTurnContext(
        generated_context_drafts=generated_context_drafts,
        chat_context=chat_context(
            project_id=project_id,
            current_pdf=resolved_current_pdf.context,
            baseline=baseline,
            payload=payload,
        ),
        checkpoint_context_facts=checkpoint_context_facts,
    )


async def resolve_replay_turn_context(
    *,
    session: AsyncSession,
    repository: ChatRepository,
    thread: ChatThread,
    project_id: UUID,
    payload: ChatEditCommand,
    document_loader: ProjectDocumentLoader,
    workspace_state: ThreadWorkspaceState,
) -> ResolvedTurnContext:
    """Resolve only live tool/UI context; checkpoint messages own replay input."""

    resolved_current_pdf = await resolve_current_pdf_for_workspace(
        session=session,
        workspace_state=workspace_state,
        document_loader=document_loader,
    )
    snapshots = tuple(await document_loader.list())
    baseline = PdfChatContextBaseline(
        project_document_snapshots=snapshots,
        initial_current_pdf=resolved_current_pdf.context,
    )
    return ResolvedTurnContext(
        generated_context_drafts=(),
        chat_context=chat_context(
            project_id=project_id,
            current_pdf=resolved_current_pdf.context,
            baseline=baseline,
            payload=payload,
        ),
    )


async def resolve_regeneration_turn_context(
    *,
    session: AsyncSession,
    repository: ChatRepository,
    thread: ChatThread,
    project_id: UUID,
    payload: ChatRegenerateCommand,
    document_loader: ProjectDocumentLoader,
    workspace_state: ThreadWorkspaceState,
) -> ResolvedRegenerationTurnContext:
    """Resolve live tool/UI context while checkpoint messages own replay input."""

    resolved_current_pdf = await resolve_current_pdf_for_workspace(
        session=session,
        workspace_state=workspace_state,
        document_loader=document_loader,
    )
    snapshots = tuple(await document_loader.list())
    baseline = PdfChatContextBaseline(
        project_document_snapshots=snapshots,
        initial_current_pdf=resolved_current_pdf.context,
    )
    return ResolvedRegenerationTurnContext(
        generated_context_drafts=(),
        chat_context=chat_context(
            project_id=project_id,
            current_pdf=resolved_current_pdf.context,
            baseline=baseline,
            payload=payload,
        ),
    )


def should_include_checkpoint_reading_position(
    *,
    is_initial_turn: bool,
    current_pdf: CurrentPdfContext,
    latest_reading_position: CurrentPdfContext | None,
) -> bool:
    """Announce each checkpoint-owned noninitial reading position only once."""

    return (
        (current_pdf.page is not None or bool(current_pdf.document_id))
        and not is_initial_turn
        and (
            latest_reading_position is None
            or current_pdf.key() != latest_reading_position.key()
        )
    )
