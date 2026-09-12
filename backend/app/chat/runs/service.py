"""Prepare new, regenerate, and edit chat runs before assistant execution."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Protocol, TypeVar, cast
from uuid import UUID, uuid4

from langchain_core.messages import BaseMessage
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.enums import ChatMessageRole
from app.chat.checkpoints import (
    CanonicalCheckpointError,
    CanonicalCheckpointRef,
)
from app.chat.context.checkpoint_context import CheckpointContextResult
from app.chat.agent.runtime_config import PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    ChatTurnReplayUnavailableError,
    InvalidChatEditError,
    InvalidChatRegenerationError,
    ThreadNotFoundError,
)
from app.chat.agent.turn_input import build_pdf_turn_agent_input
from app.chat.agent.checkpoint_history import CheckpointTurnReplay
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.context.types import PreparedPdfChatContext
from app.chat.context.message_metadata_types import (
    HumanChatMessageMetadataDecodeError,
    human_metadata_from_storage,
)
from app.chat.runs.message_metadata import (
    message_metadata_from_selections as _message_metadata_from_selections,
)
from app.chat.runs.commands import (
    ChatEditCommand,
    ChatRegenerateCommand,
    ChatSubmitCommand,
)
from app.chat.models import ChatMessage, ChatThread
from app.chat.initial_title import InitialTitleGenerationRequest
from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
    ChatMessageUpdatePlan,
    ChatReplacementPlan,
    EditReplacementPlan,
    UnansweredRegenerationReplacementPlan,
)
from app.chat.runs.regeneration import (
    RegenerationEligibility,
    resolve_regeneration_eligibility,
)
from app.chat.repository import (
    CHAT_TITLE_SOURCE_FALLBACK,
    CHAT_TITLE_SOURCE_METADATA_KEY,
    ChatRepository,
)
from app.chat.runs.document_loader import CachedProjectDocumentLoader
from app.chat.runs.selection_admission import admit_chat_selections
from app.chat.runs.chat_annotation_admission import admit_text_annotations
from app.chat.exceptions import ChatMessageEmptyError
from app.chat.runs.turn_context import (
    resolve_new_turn_context as _resolve_new_turn_context,
    resolve_live_turn_context as _resolve_live_turn_context,
)
from app.documents.chat_anchors.service import DocumentChatAnchorService
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from app.core.config import Settings
from app.llm_registry.route_authority import LlmTaskRouter
from app.llm_registry.task_routing import LlmTaskKind
from app.chat.thread_workspace_state import thread_metadata_mapping


class CanonicalRunBaseKind(StrEnum):
    EMPTY_THREAD = "empty_thread"
    CLEAN_ROOT = "clean_root"
    CHECKPOINT = "checkpoint"


class ChatCheckpointHistory(Protocol):
    """Process-local checkpoint reads needed while preparing a chat run."""

    async def latest_turn_replay_base(
        self,
        *,
        thread_id: UUID,
        canonical_final_assistant: ChatMessage,
    ) -> CanonicalCheckpointRef | None: ...

    async def resolve_canonical_head(
        self,
        *,
        thread_id: UUID,
        assistant_message: ChatMessage,
    ) -> CanonicalCheckpointRef: ...

    async def context_facts_for_checkpoint(
        self,
        *,
        thread_id: UUID,
        ref: CanonicalCheckpointRef,
    ) -> CheckpointContextResult: ...

    async def replay_turn_input(
        self,
        *,
        thread_id: UUID,
        canonical_final_assistant: ChatMessage,
        human_message_id: UUID,
        replacement_human_content: str | None = None,
        allow_clean_root: bool = False,
    ) -> CheckpointTurnReplay: ...

    async def replay_turn_input_checkpoint(
        self,
        *,
        thread_id: UUID,
        human_message: ChatMessage,
        expected_base: CanonicalCheckpointRef | None,
        replacement_human_content: str | None = None,
        allow_clean_root: bool = False,
    ) -> CheckpointTurnReplay: ...


_ChatCommand = TypeVar(
    "_ChatCommand", ChatSubmitCommand, ChatRegenerateCommand, ChatEditCommand
)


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
        """Represent a SQL-empty thread before its explicit input root is seeded."""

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
    """Immutable prepared run state handed to process-owned execution.

    LangGraph messages are detached from their mutable integration values at
    construction. The already immutable admitted PDF context is retained as one
    typed domain value without serialization or repeated hydration.
    """

    thread_id: UUID
    human_message_id: UUID
    turn_id: UUID
    canonical_base: CanonicalRunBase
    input_checkpoint_id: str | None
    initial_title_request: InitialTitleGenerationRequest | None
    _agent_messages: tuple[BaseMessage, ...] = field(repr=False)
    _context: PreparedPdfChatContext = field(repr=False)
    _replacement_plan: ChatReplacementPlan | None = field(repr=False)

    def __init__(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
        agent_input: PdfTurnAgentInput,
        context: PreparedPdfChatContext,
        canonical_base: CanonicalRunBase,
        input_checkpoint_id: str | None = None,
        replacement_plan: ChatReplacementPlan | None = None,
        initial_title_request: InitialTitleGenerationRequest | None = None,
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
        if input_checkpoint_id is not None and not input_checkpoint_id.strip():
            raise ValueError("Input checkpoint id must be nonblank.")
        object.__setattr__(self, "input_checkpoint_id", input_checkpoint_id)
        if (
            initial_title_request is not None
            and initial_title_request.thread_id != thread_id
        ):
            raise ValueError("Initial title request changed thread identity.")
        object.__setattr__(self, "initial_title_request", initial_title_request)
        object.__setattr__(
            self,
            "_agent_messages",
            tuple(message.model_copy(deep=True) for message in agent_input["messages"]),
        )
        object.__setattr__(self, "_context", context)
        object.__setattr__(self, "_replacement_plan", replacement_plan)

    @property
    def agent_input(self) -> PdfTurnAgentInput:
        return {
            "messages": [
                message.model_copy(deep=True) for message in self._agent_messages
            ]
        }

    @property
    def context(self) -> PreparedPdfChatContext:
        return self._context

    @property
    def replacement_plan(self) -> ChatReplacementPlan | None:
        return self._replacement_plan

    def with_input_checkpoint(self, checkpoint_id: str) -> "PreparedChatRun":
        """Return the same prepared turn rooted at its persisted input boundary."""

        return PreparedChatRun(
            thread_id=self.thread_id,
            human_message_id=self.human_message_id,
            turn_id=self.turn_id,
            agent_input=self.agent_input,
            context=self.context,
            canonical_base=self.canonical_base,
            input_checkpoint_id=checkpoint_id,
            replacement_plan=self.replacement_plan,
            initial_title_request=self.initial_title_request,
        )


class ChatRunService:
    """Prepare chat runs before streaming starts.

    The ``*_for_streaming`` methods are explicit pre-stream transaction
    participants: the preparation authority commits their human/context state
    as the durable admission boundary. The retained producer persists assistant
    output through a fresh session.
    """

    def __init__(
        self,
        session: AsyncSession,
        checkpoint_history: ChatCheckpointHistory,
        *,
        settings: Settings,
    ) -> None:
        self.session = session
        self.checkpoint_history = checkpoint_history
        self.settings = settings
        self.repository = ChatRepository(session)

    async def prepare_new_run_for_streaming(
        self,
        *,
        thread_id: UUID,
        payload: ChatSubmitCommand,
    ) -> PreparedChatRun:
        """Prepare a new human turn in the caller-owned transaction."""

        payload = await self._resolve_agent_route(payload)

        thread = await require_thread(self.repository, thread_id)
        document_loader = CachedProjectDocumentLoader(
            session=self.session,
            project_id=thread.project_id,
        )
        valid_document_ids = await document_loader.document_ids()
        workspace_state = await self.repository.replace_thread_workspace_state(
            thread,
            open_document_ids=payload.workspace_open_document_ids,
            active_document_id=payload.workspace_active_document_id,
            page_by_document_id=payload.workspace_page_by_document_id,
            valid_document_ids=valid_document_ids,
        )
        with self.session.no_autoflush:
            latest_visible = await self.repository.get_latest_visible_message(thread_id)
            canonical_base = await self._base_after_visible_message(
                thread_id=thread_id,
                message=latest_visible,
                missing_checkpoint_detail=(
                    "Cannot start a new turn because canonical checkpoint ancestry is unavailable."
                ),
            )
            human_message_id = uuid4()
            turn_id = uuid4()
            selections = await admit_chat_selections(
                requests=payload.selections,
                document_loader=document_loader,
            )
            chat_annotations = await admit_text_annotations(
                requests=payload.chat_annotations,
                session=self.session,
                project_id=thread.project_id,
                thread_id=thread_id,
                latest_message=latest_visible,
            )
            if not payload.message.strip() and not selections and not chat_annotations:
                raise ChatMessageEmptyError()
            is_initial_turn = latest_visible is None
            try:
                prior_checkpoint_context = (
                    CheckpointContextResult.new_thread()
                    if canonical_base.checkpoint_ref is None
                    else await self.checkpoint_history.context_facts_for_checkpoint(
                        thread_id=thread_id,
                        ref=canonical_base.checkpoint_ref,
                    )
                )
            except CanonicalCheckpointError as exc:
                raise ChatCheckpointUnavailableError(
                    "Cannot start a new turn because canonical checkpoint context "
                    "is unavailable."
                ) from exc
            resolved_context = await _resolve_new_turn_context(
                session=self.session,
                repository=self.repository,
                thread=thread,
                project_id=thread.project_id,
                payload=payload,
                selections=selections,
                chat_annotations=chat_annotations,
                document_loader=document_loader,
                workspace_state=workspace_state,
                prior_checkpoint_context=prior_checkpoint_context,
                is_initial_turn=is_initial_turn,
            )
        human_message = await self.repository.create_human_message(
            thread_id=thread_id,
            content=payload.message,
            message_id=human_message_id,
            metadata_json=_message_metadata_from_selections(
                selections, chat_annotations
            ),
            turn_id=turn_id,
        )
        await DocumentChatAnchorService(
            DocumentChatAnchorRepository(self.session)
        ).create_for_submitted_message_selections(
            human_message=human_message,
            selections=selections,
        )
        await self.repository.advance_canonical_revision(thread_id)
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
                checkpoint_context_facts=resolved_context.checkpoint_context_facts,
            ),
            context=resolved_context.chat_context,
            canonical_base=canonical_base,
            initial_title_request=self._initial_title_request(
                thread=thread,
                payload=payload,
                is_initial_turn=is_initial_turn,
            ),
        )

    async def prepare_regeneration_for_streaming_target(
        self,
        *,
        thread_id: UUID,
        target_message_id: UUID,
        payload: ChatRegenerateCommand,
    ) -> PreparedChatRun:
        """Validate an AI SDK regeneration target against canonical SQL state."""

        payload = await self._resolve_agent_route(payload)

        thread = await require_thread(self.repository, thread_id)
        eligibility = await resolve_regeneration_eligibility(
            repository=self.repository,
            thread_id=thread_id,
        )
        if (
            target_message_id != eligibility.target.human_message_id
            and target_message_id != eligibility.target.expected_assistant_message_id
        ):
            raise InvalidChatRegenerationError(
                "The regeneration message target is stale."
            )
        assistant_message = eligibility.assistant_message
        try:
            if assistant_message is None:
                canonical_base = await self._unanswered_regeneration_base(
                    thread_id=thread_id,
                    eligibility=eligibility,
                )
                if eligibility.human_message.input_checkpoint_id is None:
                    raise CanonicalCheckpointError(
                        "Turn input checkpoint reference is missing."
                    )
                checkpoint_replay = (
                    await self.checkpoint_history.replay_turn_input_checkpoint(
                        thread_id=thread_id,
                        human_message=eligibility.human_message,
                        expected_base=canonical_base.checkpoint_ref,
                        allow_clean_root=eligibility.is_initial_turn,
                    )
                )
                input_checkpoint_id = eligibility.human_message.input_checkpoint_id
            else:
                checkpoint_replay = await self.checkpoint_history.replay_turn_input(
                    thread_id=thread_id,
                    canonical_final_assistant=assistant_message,
                    human_message_id=eligibility.target.human_message_id,
                    allow_clean_root=eligibility.is_initial_turn,
                )
                canonical_base = (
                    CanonicalRunBase.clean_root()
                    if checkpoint_replay.base is None
                    else CanonicalRunBase.checkpoint(checkpoint_replay.base)
                )
                input_checkpoint_id = None
        except CanonicalCheckpointError as exc:
            raise ChatCheckpointUnavailableError(
                "Cannot regenerate this response because its checkpoint history is unavailable."
            ) from exc
        document_loader = CachedProjectDocumentLoader(
            session=self.session,
            project_id=thread.project_id,
        )
        workspace_state = await self.repository.read_thread_workspace_state(
            thread,
            project_document_ids=await document_loader.document_ids(),
        )
        live_context = await _resolve_live_turn_context(
            session=self.session,
            project_id=thread.project_id,
            payload=payload,
            document_loader=document_loader,
            workspace_state=workspace_state,
        )
        return PreparedChatRun(
            thread_id=thread_id,
            human_message_id=eligibility.target.human_message_id,
            turn_id=eligibility.turn_id,
            agent_input={"messages": list(checkpoint_replay.messages)},
            context=live_context,
            canonical_base=canonical_base,
            input_checkpoint_id=input_checkpoint_id,
            replacement_plan=_regeneration_replacement_plan(eligibility=eligibility),
        )

    async def prepare_edit_for_streaming(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        payload: ChatEditCommand,
    ) -> PreparedChatRun:
        """Prepare a canonical human edit and defer suffix replacement until success."""

        payload = await self._resolve_agent_route(payload)
        thread = await require_thread(self.repository, thread_id)
        human_message = _require_human_message(
            await self.repository.get_message_by_role(
                thread_id=thread_id,
                message_id=human_message_id,
                role=ChatMessageRole.human,
            )
        )
        document_loader = CachedProjectDocumentLoader(
            session=self.session,
            project_id=thread.project_id,
        )
        valid_document_ids = await document_loader.document_ids()
        workspace_state = await self.repository.replace_thread_workspace_state(
            thread,
            open_document_ids=payload.workspace_open_document_ids,
            active_document_id=payload.workspace_active_document_id,
            page_by_document_id=payload.workspace_page_by_document_id,
            valid_document_ids=valid_document_ids,
        )
        with self.session.no_autoflush:
            turn_id = human_message.turn_id
            if turn_id is None:
                raise ChatTurnReplayUnavailableError()
            try:
                human_metadata = human_metadata_from_storage(
                    human_message.metadata_json
                )
            except HumanChatMessageMetadataDecodeError as exc:
                raise ChatTurnReplayUnavailableError() from exc
            selections = () if human_metadata is None else human_metadata.selections
            chat_annotations = (
                () if human_metadata is None else human_metadata.chat_annotations
            )
            if not payload.message.strip() and not selections and not chat_annotations:
                raise ChatMessageEmptyError()
            following_messages = await self.repository.list_visible_messages_after(
                thread_id=thread_id,
                message=human_message,
            )
            preceding_message = await self.repository.get_visible_message_before(
                thread_id=thread_id,
                message=human_message,
            )
            canonical_assistant = next(
                (
                    message
                    for message in following_messages
                    if message.role == ChatMessageRole.ai
                ),
                None,
            )
            try:
                if canonical_assistant is None:
                    if preceding_message is None:
                        canonical_base = CanonicalRunBase.clean_root()
                    elif preceding_message.role != ChatMessageRole.ai:
                        raise CanonicalCheckpointError(
                            "Edited human canonical predecessor is invalid."
                        )
                    else:
                        canonical_base = CanonicalRunBase.checkpoint(
                            await self.checkpoint_history.resolve_canonical_head(
                                thread_id=thread_id,
                                assistant_message=preceding_message,
                            )
                        )
                    if human_message.input_checkpoint_id is None:
                        raise CanonicalCheckpointError(
                            "Turn input checkpoint reference is missing."
                        )
                    checkpoint_replay = (
                        await self.checkpoint_history.replay_turn_input_checkpoint(
                            thread_id=thread_id,
                            human_message=human_message,
                            expected_base=canonical_base.checkpoint_ref,
                            replacement_human_content=payload.message,
                            allow_clean_root=preceding_message is None,
                        )
                    )
                else:
                    checkpoint_replay = await self.checkpoint_history.replay_turn_input(
                        thread_id=thread_id,
                        canonical_final_assistant=canonical_assistant,
                        human_message_id=human_message_id,
                        replacement_human_content=payload.message,
                        allow_clean_root=preceding_message is None,
                    )
                    canonical_base = (
                        CanonicalRunBase.clean_root()
                        if checkpoint_replay.base is None
                        else CanonicalRunBase.checkpoint(checkpoint_replay.base)
                    )
            except CanonicalCheckpointError as exc:
                raise ChatCheckpointUnavailableError(
                    "Cannot edit this message because its checkpoint history is unavailable."
                ) from exc
            live_context = await _resolve_live_turn_context(
                session=self.session,
                project_id=thread.project_id,
                payload=payload,
                document_loader=document_loader,
                workspace_state=workspace_state,
            )
        following_message_ids = tuple(message.id for message in following_messages)
        prepared = PreparedChatRun(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            agent_input={"messages": list(checkpoint_replay.messages)},
            context=live_context,
            canonical_base=canonical_base,
            replacement_plan=EditReplacementPlan(
                human_message_id=human_message_id,
                turn_id=turn_id,
                delete_message_ids=following_message_ids,
                human_message_update=ChatMessageUpdatePlan(
                    content=payload.message,
                    selections=selections,
                    chat_annotations=chat_annotations,
                ),
            ),
        )
        return prepared

    async def _resolve_agent_route(
        self,
        payload: _ChatCommand,
    ) -> _ChatCommand:
        requested = payload.agent_runtime_override
        router = LlmTaskRouter(self.session)
        route = await router.resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=self.settings,
            route_ref=requested.route_ref,
            reasoning_effort=requested.reasoning_effort,
        )
        return cast(
            _ChatCommand,
            replace(
                payload,
                agent_runtime_override=requested.resolved(
                    route,
                    thinking_enabled=self.settings.llm_thinking_enabled,
                ),
            ),
        )

    def _initial_title_request(
        self,
        *,
        thread: ChatThread,
        payload: ChatSubmitCommand,
        is_initial_turn: bool,
    ) -> InitialTitleGenerationRequest | None:
        if not is_initial_turn or (
            thread_metadata_mapping(thread.metadata_json).get(
                CHAT_TITLE_SOURCE_METADATA_KEY
            )
            != CHAT_TITLE_SOURCE_FALLBACK
        ):
            return None
        chat_route = payload.agent_runtime_override.resolved_route
        if chat_route is None:
            raise RuntimeError("Resolved chat route is missing from admitted payload.")
        return InitialTitleGenerationRequest(
            thread_id=thread.id,
            message=payload.message
            if payload.message.strip()
            else "\n\n".join(
                selection.selected_text or selection.text
                for selection in payload.selections
            ),
            fallback_route=chat_route,
        )

    async def _unanswered_regeneration_base(
        self,
        *,
        thread_id: UUID,
        eligibility: RegenerationEligibility,
    ) -> CanonicalRunBase:
        """Select retry ancestry only from the canonical SQL transcript."""

        if eligibility.is_initial_turn:
            return CanonicalRunBase.clean_root()
        preceding_message = eligibility.preceding_message
        if preceding_message is None or preceding_message.role != ChatMessageRole.ai:
            raise CanonicalCheckpointError(
                "Unanswered canonical predecessor is invalid."
            )
        ref = await self.checkpoint_history.resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=preceding_message,
        )
        return CanonicalRunBase.checkpoint(ref)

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


def _regeneration_replacement_plan(
    *,
    eligibility: RegenerationEligibility,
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


def _require_human_message(target: ChatMessage | None) -> ChatMessage:
    if target is None or target.role != ChatMessageRole.human:
        raise InvalidChatEditError("The target message is not a user message.")
    return target
