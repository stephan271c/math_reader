"""Read SQL-selected PDF-chat state through the compiled LangGraph agent."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING
from uuid import UUID

from deepagents.middleware.summarization import SUMMARIZATION_EVENT_KEY
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import StateSnapshot

from app.chat.agent.compaction import effective_compaction_messages
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_CHECKPOINT_KIND_METADATA_KEY,
    CHAT_HUMAN_MESSAGE_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
    PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND,
    pdf_chat_agent_config,
)
from app.chat.checkpoints import (
    CanonicalCheckpointError,
    CanonicalCheckpointRef,
    canonical_assistant_metadata,
    canonical_ref_from_assistant,
)
from app.chat.context.checkpoint_context import (
    CHECKPOINT_CONTEXT_FACTS_KEY,
    CheckpointContextFacts,
    CheckpointContextResult,
)
from app.chat.message_parts import (
    MessagePartsDecodeError,
    human_text_from_message_parts,
    message_parts_from_storage,
)
from app.chat.models import ChatMessage
from app.llm_registry.provenance import (
    ModelExecutionRef,
    ModelExecutionRefDecodeError,
    model_execution_refs_from_checkpoint_messages,
)

if TYPE_CHECKING:
    from app.chat.agent.pdf_chat import PdfChatAgent


class PdfChatCheckpointHistory:
    """Resolve exact accepted state and the boundary before an owned turn.

    LangGraph owns channel reconstruction, including delta snapshots and writes.
    SQL owns which checkpoint is accepted; the saver's latest branch never
    replaces a selected checkpoint.
    """

    def __init__(
        self, *, agent: PdfChatAgent, checkpointer: BaseCheckpointSaver
    ) -> None:
        self.agent = agent
        self.checkpointer = checkpointer

    async def canonical_ref_for_completed_assistant(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        assistant_run_id: UUID,
    ) -> CanonicalCheckpointRef:
        """Find completed state produced by this exact successful invocation."""

        async for state in self.agent.aget_state_history(
            pdf_chat_agent_config(str(thread_id)),
            filter={
                CHAT_TURN_ID_METADATA_KEY: str(turn_id),
                CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(assistant_run_id),
            },
        ):
            messages = _state_messages(state)
            if (
                not state.next
                and messages
                and isinstance(messages[-1], AIMessage)
                and not messages[-1].tool_calls
            ):
                checkpoint_id = _scoped_checkpoint_id(state.config, thread_id)
                ref = CanonicalCheckpointRef(
                    checkpoint_id=checkpoint_id,
                    turn_id=turn_id,
                    producer_assistant_run_id=assistant_run_id,
                )
                self._validate_canonical_head(state=state, expected_ref=ref)
                return ref
        raise CanonicalCheckpointError(
            "The completed assistant checkpoint is unavailable."
        )

    async def resolve_canonical_head(
        self,
        *,
        thread_id: UUID,
        assistant_message: ChatMessage,
    ) -> CanonicalCheckpointRef:
        ref = canonical_ref_from_assistant(assistant_message, thread_id=thread_id)
        await self.state_for_checkpoint(thread_id=thread_id, ref=ref)
        return ref

    async def state_for_checkpoint(
        self, *, thread_id: UUID, ref: CanonicalCheckpointRef
    ) -> StateSnapshot:
        """Return fully reconstructed state at the application's exact reference."""

        state = await self._load_state(thread_id, ref.checkpoint_id)
        self._validate_canonical_head(state=state, expected_ref=ref)
        return state

    async def context_facts_for_checkpoint(
        self,
        *,
        thread_id: UUID,
        ref: CanonicalCheckpointRef,
    ) -> CheckpointContextResult:
        state = await self.state_for_checkpoint(thread_id=thread_id, ref=ref)
        for message in reversed(_state_messages(state)):
            if not isinstance(message, HumanMessage):
                continue
            raw = message.response_metadata.get(CHECKPOINT_CONTEXT_FACTS_KEY)
            if raw is None:
                continue
            try:
                return CheckpointContextResult.present(
                    CheckpointContextFacts.from_metadata(raw)
                )
            except (TypeError, ValueError, RuntimeError) as exc:
                raise CanonicalCheckpointError(
                    "Checkpoint context facts are invalid."
                ) from exc
        return CheckpointContextResult.pre_sidecar()

    async def model_execution_refs_for_checkpoint(
        self,
        *,
        thread_id: UUID,
        ref: CanonicalCheckpointRef,
        human_message_id: UUID,
    ) -> tuple[ModelExecutionRef, ...]:
        state = await self.state_for_checkpoint(thread_id=thread_id, ref=ref)
        try:
            return model_execution_refs_from_checkpoint_messages(
                _state_messages(state), after_human_message_id=human_message_id
            )
        except ModelExecutionRefDecodeError as exc:
            raise CanonicalCheckpointError(str(exc)) from exc

    async def messages_for_checkpoint(
        self,
        *,
        thread_id: UUID,
        ref: CanonicalCheckpointRef,
    ) -> tuple[BaseMessage, ...]:
        state = await self.state_for_checkpoint(thread_id=thread_id, ref=ref)
        return tuple(
            message.model_copy(deep=True) for message in _state_messages(state)
        )

    async def model_messages_for_checkpoint(
        self,
        *,
        thread_id: UUID,
        ref: CanonicalCheckpointRef,
    ) -> tuple[BaseMessage, ...]:
        """Return the summary and recent tail used for model context accounting."""
        state = await self.state_for_checkpoint(thread_id=thread_id, ref=ref)
        return tuple(
            message.model_copy(deep=True)
            for message in effective_compaction_messages(
                _state_messages(state),
                state.values.get(SUMMARIZATION_EVENT_KEY),
            )
        )

    async def replay_turn_input(
        self,
        *,
        thread_id: UUID,
        canonical_final_assistant: ChatMessage,
        human_message_id: UUID,
        expected_base: CanonicalCheckpointRef | None,
        replacement_human_content: str | None = None,
    ) -> tuple[BaseMessage, ...]:
        if canonical_assistant_metadata(
            canonical_final_assistant, thread_id=thread_id
        ).fork_seed:
            raise CanonicalCheckpointError(
                "Inherited turns have no fork-owned replay checkpoint."
            )
        if expected_base is not None:
            await self.state_for_checkpoint(thread_id=thread_id, ref=expected_base)
        final_ref = canonical_ref_from_assistant(
            canonical_final_assistant, thread_id=thread_id
        )
        state = await self.state_for_checkpoint(thread_id=thread_id, ref=final_ref)
        messages = _turn_input_messages(
            state,
            human_message_id=human_message_id,
            replacement_human_content=replacement_human_content,
        )
        return tuple(messages)

    async def replay_turn_input_checkpoint(
        self,
        *,
        thread_id: UUID,
        human_message: ChatMessage,
        expected_base: CanonicalCheckpointRef | None,
        replacement_human_content: str | None = None,
    ) -> tuple[BaseMessage, ...]:
        """Load the exact human-owned pre-model checkpoint selected by SQL."""

        if human_message.thread_id != thread_id:
            raise CanonicalCheckpointError("Canonical human belongs to another thread.")
        checkpoint_id = human_message.input_checkpoint_id
        if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
            raise CanonicalCheckpointError(
                "Turn input checkpoint reference is missing."
            )
        state = await self._load_state(thread_id, checkpoint_id)
        assert state.metadata is not None
        if (
            human_message.turn_id is None
            or state.metadata.get(CHAT_CHECKPOINT_KIND_METADATA_KEY)
            != PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND
            or state.metadata.get(CHAT_TURN_ID_METADATA_KEY)
            != str(human_message.turn_id)
            or state.metadata.get(CHAT_HUMAN_MESSAGE_ID_METADATA_KEY)
            != str(human_message.id)
        ):
            raise CanonicalCheckpointError("Turn input checkpoint identity is invalid.")
        if expected_base is not None:
            await self.state_for_checkpoint(thread_id=thread_id, ref=expected_base)
        stored_messages = _state_messages(state)
        owning_human_indexes = [
            index
            for index, message in enumerate(stored_messages)
            if isinstance(message, HumanMessage)
            and str(message.id) == str(human_message.id)
        ]
        if owning_human_indexes != [len(stored_messages) - 1]:
            raise CanonicalCheckpointError("Turn input checkpoint state is invalid.")
        messages = _turn_input_messages(state, human_message_id=human_message.id)
        try:
            canonical_human_content = human_text_from_message_parts(
                message_parts_from_storage(
                    human_message.parts_json, message_id=human_message.id
                )
            )
        except MessagePartsDecodeError as exc:
            raise CanonicalCheckpointError(
                "Canonical human message is invalid."
            ) from exc
        if messages[-1].content != canonical_human_content:
            raise CanonicalCheckpointError(
                "Turn input checkpoint human content is not canonical."
            )
        if replacement_human_content is not None:
            messages[-1] = messages[-1].model_copy(
                update={"content": replacement_human_content}, deep=True
            )
        return tuple(messages)

    async def delete_thread(self, thread_id: UUID) -> None:
        await self.checkpointer.adelete_thread(f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}")

    async def _load_state(self, thread_id: UUID, checkpoint_id: str) -> StateSnapshot:
        state = await self.agent.aget_state(
            pdf_chat_agent_config(str(thread_id), checkpoint_id=checkpoint_id)
        )
        # Native aget_state returns an empty snapshot when the exact id is absent.
        if state.metadata is None:
            raise CanonicalCheckpointError(
                f"Missing checkpoint {checkpoint_id} for thread {thread_id}."
            )
        if _scoped_checkpoint_id(state.config, thread_id) != checkpoint_id:
            raise CanonicalCheckpointError("Checkpoint id is invalid.")
        if (
            state.metadata.get(CHAT_THREAD_ID_METADATA_KEY) != str(thread_id)
            or state.metadata.get(PDF_CHAT_CHECKPOINT_NS_METADATA_KEY)
            != PDF_CHAT_CHECKPOINT_NS
        ):
            raise CanonicalCheckpointError("Checkpoint application scope is invalid.")
        return state

    @staticmethod
    def _validate_canonical_head(
        *, state: StateSnapshot, expected_ref: CanonicalCheckpointRef
    ) -> None:
        metadata = state.metadata
        if metadata is None or metadata.get(CHAT_TURN_ID_METADATA_KEY) != str(
            expected_ref.turn_id
        ):
            raise CanonicalCheckpointError("Canonical checkpoint turn is invalid.")
        if metadata.get(CHAT_ASSISTANT_RUN_ID_METADATA_KEY) != str(
            expected_ref.producer_assistant_run_id
        ):
            raise CanonicalCheckpointError("Canonical checkpoint producer is invalid.")
        if (
            metadata.get(CHAT_CHECKPOINT_KIND_METADATA_KEY)
            == PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND
        ):
            raise CanonicalCheckpointError(
                "Canonical assistant checkpoint is a turn input checkpoint."
            )
        messages = _state_messages(state)
        if not messages or not isinstance(messages[-1], AIMessage):
            raise CanonicalCheckpointError(
                "Canonical checkpoint does not end with an assistant message."
            )


def _scoped_checkpoint_id(config: Mapping[str, object], thread_id: UUID) -> str:
    configurable = config.get("configurable")
    if not isinstance(configurable, Mapping):
        raise CanonicalCheckpointError("Checkpoint config is invalid.")
    if configurable.get("thread_id") != f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}":
        raise CanonicalCheckpointError("Checkpoint thread is invalid.")
    if configurable.get("checkpoint_ns") != "":
        raise CanonicalCheckpointError("Checkpoint namespace is invalid.")
    checkpoint_id = configurable.get("checkpoint_id")
    if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
        raise CanonicalCheckpointError("Checkpoint id is invalid.")
    return checkpoint_id


def _state_messages(state: StateSnapshot) -> list[BaseMessage]:
    if not isinstance(state.values, Mapping):
        raise CanonicalCheckpointError("Checkpoint state is invalid.")
    messages = state.values.get("messages")
    if not isinstance(messages, list) or not all(
        isinstance(message, BaseMessage) for message in messages
    ):
        raise CanonicalCheckpointError("Checkpoint messages are invalid.")
    return messages


def _turn_input_messages(
    state: StateSnapshot,
    *,
    human_message_id: UUID,
    replacement_human_content: str | None = None,
) -> list[BaseMessage]:
    messages = _state_messages(state)
    target_index = next(
        (
            index
            for index, message in enumerate(messages)
            if isinstance(message, HumanMessage)
            and str(message.id) == str(human_message_id)
        ),
        None,
    )
    if target_index is None:
        raise CanonicalCheckpointError(
            "Checkpoint does not contain the target human message."
        )
    prior_ai_index = next(
        (
            index
            for index in range(target_index - 1, -1, -1)
            if isinstance(messages[index], AIMessage)
        ),
        -1,
    )
    turn_input = [
        message.model_copy(deep=True)
        for message in messages[prior_ai_index + 1 : target_index + 1]
    ]
    if replacement_human_content is not None:
        turn_input[-1] = turn_input[-1].model_copy(
            update={"content": replacement_human_content}, deep=True
        )
    return turn_input


__all__ = ["PdfChatCheckpointHistory"]
