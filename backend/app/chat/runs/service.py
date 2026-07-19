"""Prepare new, regenerate, and edit chat runs before assistant execution."""

from __future__ import annotations

from copy import deepcopy
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, cast
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.enums import ChatMessageRole
from app.chat.agent.checkpoint_history import (
    CanonicalCheckpointError,
    CanonicalCheckpointRef,
)
from app.chat.agent.runtime_config import PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    ChatTurnReplayUnavailableError,
    InvalidChatEditError,
    InvalidChatRegenerationError,
    ChatSelectionContextInvalidError,
    ThreadNotFoundError,
)
from app.chat.agent.turn_input import build_pdf_turn_agent_input
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.context.types import PdfChatContext
from app.chat.runs.message_metadata import (
    EditSelectionCollectionKind,
    EditSelectionCollectionState,
    edit_selections_or_message_selections as _edit_selections_or_message_selections,
    edited_message_metadata as _edited_message_metadata,
    log_selection_debug_metrics as _log_selection_debug_metrics,
    message_metadata_from_selections as _message_metadata_from_selections,
    message_turn_id as _message_turn_id,
    stored_message_selections as _stored_message_selections,
)
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.models import ChatMessage, ChatThread
from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
    ChatMessageUpdatePlan,
    ChatReplacementPlan,
    EditReplacementPlan,
    UnansweredRegenerationReplacementPlan,
)
from app.chat.runs.regeneration import (
    EligibleRegeneration,
    IneligibleRegeneration,
    RegenerationAvailability,
    RegenerationEligibility,
    RegenerationTarget,
    require_regeneration_eligibility,
    resolve_regeneration_eligibility,
)
from app.chat.repository import ChatRepository
from app.chat.schemas import (
    ChatEditRequest,
    ChatRegenerateRequest,
    ChatRunRequest,
)
from app.chat.context.selection_types import (
    ChatSelectionSnapshot,
)
from app.chat.runs.document_loader import CachedProjectDocumentLoader
from app.chat.runs.selection_admission import admit_chat_selections
from app.chat.runs.turn_context import (
    ResolvedTurnContext,
    resolve_new_turn_context as _resolve_new_turn_context,
    resolve_regeneration_turn_context as _resolve_regeneration_turn_context,
    resolve_replay_turn_context as _resolve_replay_turn_context,
)
from app.chat.thread_workspace_state import ThreadWorkspaceState
from app.documents.chat_anchors.service import DocumentChatAnchorService
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from app.documents.repositories.documents import DocumentsRepository
from app.projects.repository import ProjectsRepository


class CanonicalRunBaseKind(StrEnum):
    EMPTY_THREAD = "empty_thread"
    CLEAN_ROOT = "clean_root"
    CHECKPOINT = "checkpoint"


class ChatCheckpointHistory(Protocol):
    """Process-local checkpoint reads needed while preparing a chat run."""

    async def checkpoint_before_turn(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        canonical_assistant: ChatMessage,
    ) -> CanonicalCheckpointRef | None: ...

    async def resolve_canonical_head(
        self,
        *,
        thread_id: UUID,
        assistant_message: ChatMessage,
    ) -> CanonicalCheckpointRef: ...


@dataclass(frozen=True, slots=True)
class CanonicalRunBase:
    """Explicit LangGraph execution base selected by the SQL transcript."""

    kind: CanonicalRunBaseKind
    checkpoint_ref: CanonicalCheckpointRef | None

    def __post_init__(self) -> None:
        if self.kind in (
            CanonicalRunBaseKind.EMPTY_THREAD,
            CanonicalRunBaseKind.CLEAN_ROOT,
        ):
            valid = self.checkpoint_ref is None
        elif self.kind == CanonicalRunBaseKind.CHECKPOINT:
            valid = isinstance(self.checkpoint_ref, CanonicalCheckpointRef) and (
                self.checkpoint_ref.checkpoint_id != PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID
            )
        else:
            valid = False
        if not valid:
            raise ValueError(
                "Canonical run base kind does not match its checkpoint reference."
            )

    @classmethod
    def initial(cls) -> CanonicalRunBase:
        """Allow raw-latest omission only for a genuinely empty thread."""

        return cls(kind=CanonicalRunBaseKind.EMPTY_THREAD, checkpoint_ref=None)

    @classmethod
    def clean_root(cls) -> CanonicalRunBase:
        """Start an explicit empty branch without inheriting raw latest state."""

        return cls(
            kind=CanonicalRunBaseKind.CLEAN_ROOT,
            checkpoint_ref=None,
        )

    @classmethod
    def checkpoint(cls, checkpoint_ref: CanonicalCheckpointRef) -> CanonicalRunBase:
        return cls(
            kind=CanonicalRunBaseKind.CHECKPOINT,
            checkpoint_ref=checkpoint_ref,
        )


@dataclass(frozen=True, slots=True, init=False)
class PreparedChatRun:
    """Detached immutable run state handed to the retained execution task.

    Mutable LangGraph and JSON context values are serialized at construction and
    freshly materialized for each consumer. Deeply immutable selection snapshots
    and runtime configuration are retained as typed values. The admitted run
    therefore cannot be changed through a request payload, ORM JSON value, or
    agent mutation.
    """

    thread_id: UUID
    human_message_id: UUID
    turn_id: UUID
    canonical_base: CanonicalRunBase
    _agent_messages: tuple[tuple[type, str], ...] = field(repr=False)
    _selections: tuple[ChatSelectionSnapshot, ...] = field(repr=False)
    _agent_runtime_override: AgentRuntimeOverride = field(repr=False)
    _context_json: str = field(repr=False)
    _replacement_plan: ChatReplacementPlan | None = field(repr=False)

    def __init__(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
        agent_input: PdfTurnAgentInput,
        context: PdfChatContext,
        canonical_base: CanonicalRunBase,
        replacement_plan: ChatReplacementPlan | None = None,
    ) -> None:
        if replacement_plan is not None and (
            replacement_plan.human_message_id != human_message_id
            or replacement_plan.turn_id != turn_id
        ):
            raise ValueError(
                "Prepared replacement identity does not match the run snapshot."
            )
        object.__setattr__(self, "thread_id", thread_id)
        object.__setattr__(self, "human_message_id", human_message_id)
        object.__setattr__(self, "turn_id", turn_id)
        object.__setattr__(self, "canonical_base", canonical_base)
        object.__setattr__(
            self,
            "_agent_messages",
            tuple(
                (type(message), message.model_dump_json())
                for message in agent_input["messages"]
            ),
        )
        object.__setattr__(
            self,
            "_selections",
            tuple(context["selections"]),
        )
        object.__setattr__(
            self,
            "_agent_runtime_override",
            context["agentRuntimeOverride"],
        )
        object.__setattr__(
            self,
            "_context_json",
            _serialize_non_selection_chat_context(context),
        )
        object.__setattr__(
            self,
            "_replacement_plan",
            _copy_replacement_plan(replacement_plan),
        )

    @property
    def agent_input(self) -> PdfTurnAgentInput:
        return {
            "messages": [
                message_class.model_validate_json(payload_json)
                for message_class, payload_json in self._agent_messages
            ]
        }

    @property
    def context(self) -> PdfChatContext:
        payload = _deserialize_non_selection_chat_context(self._context_json)
        payload["selections"] = list(self._selections)
        payload["agentRuntimeOverride"] = self._agent_runtime_override
        return cast(PdfChatContext, payload)

    @property
    def replacement_plan(self) -> ChatReplacementPlan | None:
        return _copy_replacement_plan(self._replacement_plan)


def _serialize_non_selection_chat_context(context: PdfChatContext) -> str:
    payload: dict[str, Any] = dict(context)
    del payload["selections"]
    del payload["agentRuntimeOverride"]
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _deserialize_non_selection_chat_context(raw: str) -> dict[str, Any]:
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise RuntimeError("Prepared chat context must decode to an object.")
    return payload


def _copy_replacement_plan(
    plan: ChatReplacementPlan | None,
) -> ChatReplacementPlan | None:
    """Detach editable metadata while retaining deeply immutable typed facts."""

    if plan is None:
        return None
    if isinstance(
        plan,
        (AnsweredRegenerationReplacementPlan, UnansweredRegenerationReplacementPlan),
    ):
        return plan
    if isinstance(plan, EditReplacementPlan):
        return EditReplacementPlan(
            human_message_id=plan.human_message_id,
            turn_id=plan.turn_id,
            delete_message_ids=plan.delete_message_ids,
            selection_collection_kind=plan.selection_collection_kind,
            human_message_update=ChatMessageUpdatePlan(
                content=plan.human_message_update.content,
                metadata_json=deepcopy(plan.human_message_update.metadata_json),
            ),
            generated_context_drafts=plan.generated_context_drafts,
        )
    raise RuntimeError("Prepared chat replacement plan type is invalid.")


@dataclass(slots=True)
class _LoadedThread:
    thread: ChatThread
    project_id: UUID


@dataclass(slots=True)
class _ReplayPreparation:
    """Resolved replay state for an atomic human edit."""

    human_message_id: UUID
    turn_id: UUID
    canonical_base: CanonicalRunBase
    is_initial_turn: bool
    resolved_context: ResolvedTurnContext


class ChatRunService:
    """Prepare chat runs before streaming starts.

    The ``*_for_streaming`` methods are explicit pre-stream transaction
    participants: the run hub commits their prepared human/context state as the
    durable admission boundary. Streaming persists assistant output through a
    fresh session.
    """

    def __init__(
        self,
        session: AsyncSession,
        checkpoint_history: ChatCheckpointHistory,
    ) -> None:
        self.session = session
        self.checkpoint_history = checkpoint_history
        self.repository = ChatRepository(session)

    async def prepare_new_run_for_streaming(
        self,
        *,
        thread_id: UUID,
        payload: ChatRunRequest,
    ) -> PreparedChatRun:
        """Prepare a new human turn in the caller-owned transaction."""

        loaded = await _load_thread(self.repository, thread_id)
        workspace_state = await self.repository.replace_thread_workspace_state(
            loaded.thread,
            open_document_ids=payload.workspace_state.open_document_ids,
            active_document_id=payload.workspace_state.active_document_id,
            page_by_document_id=payload.workspace_state.page_by_document_id,
        )
        latest_visible = await self.repository.get_latest_visible_message(thread_id)
        canonical_base = await self._base_after_visible_message(
            thread_id=thread_id,
            message=latest_visible,
            missing_checkpoint_detail=(
                "Cannot start a new turn because canonical checkpoint ancestry is unavailable."
            ),
        )
        human_message_id = payload.message_id
        turn_id = uuid4()
        document_loader = CachedProjectDocumentLoader(
            session=self.session,
            project_id=loaded.project_id,
        )
        selections = await admit_chat_selections(
            requests=payload.selections,
            document_loader=document_loader,
        )
        _log_selection_debug_metrics(
            selections=payload.selections,
            thread_id=thread_id,
            human_message_id=human_message_id,
        )
        is_initial_turn = latest_visible is None
        human_message = await self.repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content=payload.message,
            message_id=human_message_id,
            metadata_json=_message_metadata_from_selections(selections),
            turn_id=turn_id,
        )
        await DocumentChatAnchorService(
            DocumentsRepository(self.session),
            DocumentChatAnchorRepository(self.session),
        ).reconcile_for_submitted_message_selections(
            human_message=human_message,
            selections=selections,
        )
        resolved_context = await _resolve_new_turn_context(
            session=self.session,
            repository=self.repository,
            thread=loaded.thread,
            project_id=loaded.project_id,
            payload=payload,
            human_message_id=human_message_id,
            selections=selections,
            document_loader=document_loader,
            workspace_state=workspace_state,
        )
        await self.repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            generated_context_drafts=resolved_context.generated_context_drafts,
        )
        return PreparedChatRun(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            agent_input=build_pdf_turn_agent_input(
                human_message_id=human_message_id,
                human_content=payload.message,
                generated_context_drafts=resolved_context.generated_context_drafts,
                chat_context=resolved_context.chat_context,
                is_initial_turn=is_initial_turn,
            ),
            context=resolved_context.chat_context,
            canonical_base=canonical_base,
        )

    async def prepare_regeneration(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        payload: ChatRegenerateRequest,
    ) -> PreparedChatRun:
        """Prepare the latest admitted human turn without canonical mutation."""

        loaded = await _load_thread(self.repository, thread_id)
        eligibility = await require_regeneration_eligibility(
            repository=self.repository,
            thread_id=thread_id,
            human_message_id=human_message_id,
            expected_assistant_message_id=payload.expected_assistant_message_id,
        )
        human_message = eligibility.human_message
        selections = _stored_message_selections(human_message)
        await _require_selection_project_scope(
            projects=ProjectsRepository(self.session),
            project_id=loaded.project_id,
            selections=selections,
        )
        canonical_base = await self._regeneration_base(
            thread_id=thread_id,
            eligibility=eligibility,
        )
        resolved_context = await _resolve_regeneration_turn_context(
            repository=self.repository,
            thread=loaded.thread,
            project_id=loaded.project_id,
            payload=payload,
            human_message=human_message,
            human_message_id=eligibility.target.human_message_id,
            source_turn_id=eligibility.turn_id,
            selections=selections,
        )
        return PreparedChatRun(
            thread_id=thread_id,
            human_message_id=eligibility.target.human_message_id,
            turn_id=eligibility.turn_id,
            agent_input=build_pdf_turn_agent_input(
                human_message_id=eligibility.target.human_message_id,
                human_content=human_message.content,
                generated_context_drafts=resolved_context.generated_context_drafts,
                chat_context=resolved_context.chat_context,
                is_initial_turn=eligibility.is_initial_turn,
            ),
            context=resolved_context.chat_context,
            canonical_base=canonical_base,
            replacement_plan=_regeneration_replacement_plan(
                eligibility=eligibility,
            ),
        )

    async def regeneration_target(self, *, thread_id: UUID) -> RegenerationTarget:
        """Return a target only when its canonical execution base is available."""

        eligibility = await resolve_regeneration_eligibility(
            repository=self.repository,
            thread_id=thread_id,
        )
        await self._regeneration_base(
            thread_id=thread_id,
            eligibility=eligibility,
        )
        return eligibility.target

    async def regeneration_availability(
        self, *, thread_id: UUID
    ) -> RegenerationAvailability:
        """Distinguish proven ineligibility from unavailable canonical state."""

        try:
            target = await self.regeneration_target(thread_id=thread_id)
        except InvalidChatRegenerationError:
            return IneligibleRegeneration()
        return EligibleRegeneration(target)

    async def prepare_edit_for_streaming(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        payload: ChatEditRequest,
    ) -> PreparedChatRun:
        """Prepare a latest-human edit and defer tail replacement until success."""

        loaded = await _load_thread(self.repository, thread_id)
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
        workspace_state = await self.repository.replace_thread_workspace_state(
            loaded.thread,
            open_document_ids=payload.workspace_state.open_document_ids,
            active_document_id=payload.workspace_state.active_document_id,
            page_by_document_id=payload.workspace_state.page_by_document_id,
        )

        document_loader = CachedProjectDocumentLoader(
            session=self.session,
            project_id=loaded.project_id,
        )
        selection_collection_state = await _edit_selection_collection_state(
            payload,
            document_loader=document_loader,
        )
        selections = _edit_selections_or_message_selections(
            selection_collection_state=selection_collection_state,
            human_message=human_message,
        )
        if selection_collection_state.kind is EditSelectionCollectionKind.OMITTED:
            await _require_selection_project_scope(
                projects=ProjectsRepository(self.session),
                project_id=loaded.project_id,
                selections=selections,
            )
        if (
            selection_collection_state.kind
            is EditSelectionCollectionKind.EXPLICIT_NONEMPTY
        ):
            _log_selection_debug_metrics(
                selections=payload.selections,
                thread_id=thread_id,
                human_message_id=human_message_id,
            )
        next_metadata = _edited_message_metadata(
            selection_collection_state=selection_collection_state,
            human_message=human_message,
        )
        following_messages = await self.repository.list_visible_messages_after(
            thread_id=thread_id,
            message=human_message,
        )
        replay = await self._prepare_replay(
            loaded=loaded,
            thread_id=thread_id,
            human_message=human_message,
            payload=payload,
            selections=selections,
            document_loader=document_loader,
            workspace_state=workspace_state,
            missing_checkpoint_detail="Cannot edit this message because its checkpoint history is unavailable.",
            canonical_assistant=next(
                (
                    message
                    for message in following_messages
                    if message.role == ChatMessageRole.ai
                ),
                None,
            ),
        )
        agent_input = build_pdf_turn_agent_input(
            human_message_id=replay.human_message_id,
            human_content=payload.message,
            generated_context_drafts=replay.resolved_context.generated_context_drafts,
            chat_context=replay.resolved_context.chat_context,
            is_initial_turn=replay.is_initial_turn,
        )

        following_message_ids = tuple(message.id for message in following_messages)
        prepared = PreparedChatRun(
            thread_id=thread_id,
            human_message_id=replay.human_message_id,
            turn_id=replay.turn_id,
            agent_input=agent_input,
            context=replay.resolved_context.chat_context,
            canonical_base=replay.canonical_base,
            replacement_plan=EditReplacementPlan(
                human_message_id=replay.human_message_id,
                turn_id=replay.turn_id,
                delete_message_ids=following_message_ids,
                selection_collection_kind=selection_collection_state.kind,
                human_message_update=ChatMessageUpdatePlan(
                    content=payload.message,
                    metadata_json=next_metadata,
                ),
                generated_context_drafts=replay.resolved_context.generated_context_drafts,
            ),
        )
        return prepared

    async def _prepare_replay(
        self,
        *,
        loaded: _LoadedThread,
        thread_id: UUID,
        human_message: ChatMessage,
        payload: ChatEditRequest,
        selections: Sequence[ChatSelectionSnapshot],
        document_loader: CachedProjectDocumentLoader,
        workspace_state: ThreadWorkspaceState,
        missing_checkpoint_detail: str,
        canonical_assistant: ChatMessage | None = None,
    ) -> _ReplayPreparation:
        """Resolve checkpoint and context for an atomic human edit."""

        turn_id = _message_turn_id(human_message)
        if turn_id is None:
            raise ChatTurnReplayUnavailableError()

        human_message_id = human_message.id
        preceding_message = await self.repository.get_visible_message_before(
            thread_id=thread_id,
            message=human_message,
        )
        is_initial_turn = preceding_message is None
        try:
            if canonical_assistant is not None:
                checkpoint_ref = await self.checkpoint_history.checkpoint_before_turn(
                    thread_id=thread_id,
                    turn_id=turn_id,
                    canonical_assistant=canonical_assistant,
                )
                if checkpoint_ref is None:
                    if not is_initial_turn:
                        raise CanonicalCheckpointError(
                            "A noninitial replay has no checkpoint predecessor."
                        )
                    canonical_base = CanonicalRunBase.clean_root()
                else:
                    canonical_base = CanonicalRunBase.checkpoint(checkpoint_ref)
            else:
                canonical_base = (
                    CanonicalRunBase.clean_root()
                    if preceding_message is None
                    else await self._base_after_visible_message(
                        thread_id=thread_id,
                        message=preceding_message,
                        missing_checkpoint_detail=missing_checkpoint_detail,
                    )
                )
        except CanonicalCheckpointError as exc:
            raise ChatCheckpointUnavailableError(missing_checkpoint_detail) from exc
        resolved_context = await _resolve_replay_turn_context(
            session=self.session,
            repository=self.repository,
            thread=loaded.thread,
            project_id=loaded.project_id,
            payload=payload,
            human_message_id=human_message_id,
            source_turn_id=turn_id,
            human_content=payload.message,
            selections=selections,
            document_loader=document_loader,
            workspace_state=workspace_state,
        )
        return _ReplayPreparation(
            human_message_id=human_message_id,
            turn_id=turn_id,
            canonical_base=canonical_base,
            is_initial_turn=is_initial_turn,
            resolved_context=resolved_context,
        )

    async def _regeneration_base(
        self,
        *,
        thread_id: UUID,
        eligibility: RegenerationEligibility,
    ) -> CanonicalRunBase:
        detail = (
            "Cannot regenerate this response because its canonical checkpoint "
            "ancestry is unavailable."
        )
        try:
            if eligibility.assistant_message is not None:
                checkpoint_ref = await self.checkpoint_history.checkpoint_before_turn(
                    thread_id=thread_id,
                    turn_id=eligibility.turn_id,
                    canonical_assistant=eligibility.assistant_message,
                )
                if checkpoint_ref is None:
                    if not eligibility.is_initial_turn:
                        raise CanonicalCheckpointError(
                            "A noninitial regeneration has no checkpoint predecessor."
                        )
                    return CanonicalRunBase.clean_root()
                return CanonicalRunBase.checkpoint(checkpoint_ref)
            if eligibility.preceding_message is None:
                return CanonicalRunBase.clean_root()
            return await self._base_after_visible_message(
                thread_id=thread_id,
                message=eligibility.preceding_message,
                missing_checkpoint_detail=detail,
            )
        except CanonicalCheckpointError as exc:
            raise ChatCheckpointUnavailableError(detail) from exc

    async def _base_after_visible_message(
        self,
        *,
        thread_id: UUID,
        message: ChatMessage | None,
        missing_checkpoint_detail: str,
    ) -> CanonicalRunBase:
        if message is None:
            return CanonicalRunBase.initial()
        if message.role != ChatMessageRole.ai:
            raise ChatCheckpointUnavailableError(missing_checkpoint_detail)
        try:
            ref = await self.checkpoint_history.resolve_canonical_head(
                thread_id=thread_id,
                assistant_message=message,
            )
        except CanonicalCheckpointError as exc:
            raise ChatCheckpointUnavailableError(missing_checkpoint_detail) from exc
        return CanonicalRunBase.checkpoint(ref)


async def require_thread(repository: ChatRepository, thread_id: UUID) -> ChatThread:
    thread = await repository.get_thread_basic(thread_id)
    if thread is None:
        raise ThreadNotFoundError()
    return thread


async def _load_thread(repository: ChatRepository, thread_id: UUID) -> _LoadedThread:
    thread = await repository.get_thread_basic(thread_id)
    if thread is None:
        raise ThreadNotFoundError()
    return _LoadedThread(thread=thread, project_id=thread.project_id)


def _regeneration_replacement_plan(
    *, eligibility: RegenerationEligibility
) -> ChatReplacementPlan:
    target = eligibility.target
    if target.expected_assistant_message_id is None:
        return UnansweredRegenerationReplacementPlan(
            human_message_id=target.human_message_id,
            turn_id=eligibility.turn_id,
        )
    return AnsweredRegenerationReplacementPlan(
        human_message_id=target.human_message_id,
        turn_id=eligibility.turn_id,
        expected_assistant_message_id=target.expected_assistant_message_id,
    )


def _require_latest_human_message(
    target: ChatMessage | None,
    latest_human: ChatMessage | None,
    message_id: UUID,
) -> ChatMessage:
    if target is None or target.role != ChatMessageRole.human:
        raise InvalidChatEditError("The target message is not a user message.")
    if latest_human is None or latest_human.id != message_id:
        raise InvalidChatEditError("Only the latest user message can be edited.")
    return target


async def _edit_selection_collection_state(
    payload: ChatEditRequest,
    *,
    document_loader: CachedProjectDocumentLoader,
) -> EditSelectionCollectionState:
    """Preserve omitted/empty/non-empty collection semantics from the payload."""

    if "selections" not in payload.model_fields_set:
        return EditSelectionCollectionState.omitted()
    if not payload.selections:
        return EditSelectionCollectionState.explicit_empty()
    return EditSelectionCollectionState.explicit_nonempty(
        await admit_chat_selections(
            requests=payload.selections,
            document_loader=document_loader,
        )
    )


async def _require_selection_project_scope(
    *,
    projects: ProjectsRepository,
    project_id: UUID,
    selections: Sequence[ChatSelectionSnapshot],
) -> None:
    """Reject a complete command when any member is outside the project."""

    checked_document_ids: set[UUID] = set()
    for selection in selections:
        document_id = selection.document_id
        if document_id in checked_document_ids:
            continue
        checked_document_ids.add(document_id)
        if not await projects.has_document(project_id, document_id):
            raise ChatSelectionContextInvalidError()
