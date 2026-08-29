"""Resolve SQL-canonical PDF-chat checkpoints for latest-turn replay."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from uuid import UUID

from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.chat.agent.checkpoint_ancestry import (
    ParsedCheckpoint,
    checkpoint_ends_with_ai_message,
    iter_checkpoint_ancestry,
)
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    pdf_chat_agent_config,
)
from app.chat.checkpoints import (
    CanonicalCheckpointError,
    CanonicalCheckpointRef,
    canonical_ref_from_assistant,
)
from app.chat.context.checkpoint_context import (
    CHECKPOINT_CONTEXT_FACTS_KEY,
    CheckpointContextFacts,
    CheckpointContextResult,
)
from app.chat.models import ChatMessage
from app.llm_registry.provenance import (
    ModelExecutionRef,
    ModelExecutionRefDecodeError,
    model_execution_refs_from_checkpoint_messages,
)


class PdfChatCheckpointHistory:
    """Read canonical heads and the base before the latest logical turn."""

    def __init__(self, *, checkpointer: BaseCheckpointSaver) -> None:
        self.checkpointer = checkpointer

    async def canonical_ref_for_completed_assistant(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        assistant_run_id: UUID,
    ) -> CanonicalCheckpointRef:
        """Build a reference only for an exact, valid AI-ending checkpoint."""

        checkpoint = await self._checkpoint_after_assistant_turn(
            thread_id=thread_id,
            turn_id=turn_id,
            assistant_run_id=assistant_run_id,
        )
        if checkpoint is None:
            raise CanonicalCheckpointError(
                "The completed assistant checkpoint is unavailable."
            )
        checkpoint_id = _listed_checkpoint_id(checkpoint)
        ref = CanonicalCheckpointRef(
            checkpoint_id=checkpoint_id,
            turn_id=turn_id,
            producer_assistant_run_id=assistant_run_id,
        )
        await self._load_canonical_head(thread_id=thread_id, ref=ref)
        return ref

    async def resolve_canonical_head(
        self,
        *,
        thread_id: UUID,
        assistant_message: ChatMessage,
    ) -> CanonicalCheckpointRef:
        """Read and validate the checkpoint selected by a canonical SQL assistant."""

        ref = canonical_ref_from_assistant(
            assistant_message,
            thread_id=thread_id,
        )
        await self._load_canonical_head(thread_id=thread_id, ref=ref)
        return ref

    async def context_facts_for_checkpoint(
        self,
        *,
        thread_id: UUID,
        ref: CanonicalCheckpointRef,
    ) -> CheckpointContextResult:
        """Read facts or identify a retained checkpoint from before the sidecar."""

        checkpoint = await self._load_canonical_head(thread_id=thread_id, ref=ref)
        channel_values = checkpoint.value.checkpoint.get("channel_values")
        if not isinstance(channel_values, Mapping):
            raise CanonicalCheckpointError("Checkpoint channel values are invalid.")
        messages = channel_values.get("messages")
        if not isinstance(messages, list):
            raise CanonicalCheckpointError("Checkpoint messages are invalid.")
        for message in reversed(messages):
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
        """Read model-call route segments from the exact canonical checkpoint."""

        checkpoint = await self._load_canonical_head(thread_id=thread_id, ref=ref)
        channel_values = checkpoint.value.checkpoint.get("channel_values")
        if not isinstance(channel_values, Mapping):
            raise CanonicalCheckpointError("Checkpoint channel values are invalid.")
        try:
            return model_execution_refs_from_checkpoint_messages(
                channel_values.get("messages"),
                after_human_message_id=human_message_id,
            )
        except ModelExecutionRefDecodeError as exc:
            raise CanonicalCheckpointError(str(exc)) from exc

    async def messages_for_checkpoint(
        self,
        *,
        thread_id: UUID,
        ref: CanonicalCheckpointRef,
    ) -> tuple[BaseMessage, ...]:
        """Return the exact detached canonical model-visible message state."""

        checkpoint = await self._load_canonical_head(thread_id=thread_id, ref=ref)
        channel_values = checkpoint.value.checkpoint.get("channel_values")
        if not isinstance(channel_values, Mapping):
            raise CanonicalCheckpointError("Checkpoint channel values are invalid.")
        messages = channel_values.get("messages")
        if not isinstance(messages, list) or not all(
            isinstance(message, BaseMessage) for message in messages
        ):
            raise CanonicalCheckpointError("Checkpoint messages are invalid.")
        return tuple(message.model_copy(deep=True) for message in messages)

    async def latest_turn_replay_base(
        self,
        *,
        thread_id: UUID,
        canonical_final_assistant: ChatMessage,
    ) -> CanonicalCheckpointRef | None:
        """Return the canonical predecessor of the final assistant's logical turn.

        The SQL assistant owns the target turn identity. The walk is lazy and
        stops after reading only that turn's graph-superstep suffix plus the
        preceding assistant boundary.
        """

        final_ref = canonical_ref_from_assistant(
            canonical_final_assistant,
            thread_id=thread_id,
        )
        first = True
        async for checkpoint in iter_checkpoint_ancestry(
            checkpointer=self.checkpointer,
            thread_id=thread_id,
            head_checkpoint_id=final_ref.checkpoint_id,
        ):
            if first:
                self._validate_canonical_head(
                    expected_ref=final_ref,
                    checkpoint=checkpoint,
                )
                first = False
                continue
            if checkpoint.ref.turn_id != final_ref.turn_id:
                if not checkpoint_ends_with_ai_message(checkpoint.value):
                    raise CanonicalCheckpointError(
                        "Canonical checkpoint does not end with an assistant message."
                    )
                return checkpoint.ref
            if (
                checkpoint.ref.producer_assistant_run_id
                != final_ref.producer_assistant_run_id
            ):
                raise CanonicalCheckpointError(
                    "Latest-turn checkpoint producer is inconsistent."
                )
        if first:
            raise CanonicalCheckpointError(
                f"Canonical checkpoint {final_ref.checkpoint_id} is unavailable."
            )
        return None

    async def replay_turn_input(
        self,
        *,
        thread_id: UUID,
        canonical_final_assistant: ChatMessage,
        human_message_id: UUID,
        replacement_human_content: str | None = None,
        allow_clean_root: bool = False,
    ) -> "CheckpointTurnReplay":
        """Return the exact checkpoint-owned input for one SQL-selected turn.

        The SQL row supplies the implied turn and producer identity; only its
        checkpoint id is stored.  The returned messages stop at the target human
        input, so tool and assistant messages from the replaced execution are
        never resubmitted.
        """

        final_ref = canonical_ref_from_assistant(
            canonical_final_assistant, thread_id=thread_id
        )
        head = await self._load_canonical_head(thread_id=thread_id, ref=final_ref)
        turn_input = _turn_input_messages(
            head,
            human_message_id=human_message_id,
            replacement_human_content=replacement_human_content,
        )
        base = await self.latest_turn_replay_base(
            thread_id=thread_id,
            canonical_final_assistant=canonical_final_assistant,
        )
        if base is None and not allow_clean_root:
            raise CanonicalCheckpointError(
                "Checkpoint ancestry is truncated before the target turn."
            )
        return CheckpointTurnReplay(base=base, messages=tuple(turn_input))

    async def replay_unanswered_turn_input(
        self,
        *,
        thread_id: UUID,
        human_message: ChatMessage,
        replacement_human_content: str | None = None,
        allow_clean_root: bool = False,
    ) -> "CheckpointTurnReplay":
        """Recover one interrupted turn only when its checkpoint branch is unique."""

        turn_id = human_message.turn_id
        if turn_id is None:
            raise CanonicalCheckpointError("Unanswered human turn id is missing.")
        candidates = [
            checkpoint
            async for checkpoint in self.checkpointer.alist(
                pdf_chat_agent_config(str(thread_id)),
                filter={CHAT_TURN_ID_METADATA_KEY: str(turn_id)},
            )
        ]
        if not candidates:
            raise CanonicalCheckpointError(
                "Checkpoint history for the unanswered turn is unavailable."
            )
        producer_ids = {
            checkpoint.metadata.get(CHAT_ASSISTANT_RUN_ID_METADATA_KEY)
            for checkpoint in candidates
            if isinstance(checkpoint.metadata, Mapping)
        }
        if len(producer_ids) != 1:
            raise CanonicalCheckpointError(
                "Unanswered turn has ambiguous checkpoint branches."
            )
        head_checkpoint_id = _listed_checkpoint_id(candidates[0])
        ancestry = [
            checkpoint
            async for checkpoint in iter_checkpoint_ancestry(
                checkpointer=self.checkpointer,
                thread_id=thread_id,
                head_checkpoint_id=head_checkpoint_id,
            )
        ]
        if not ancestry or ancestry[0].ref.turn_id != turn_id:
            raise CanonicalCheckpointError("Unanswered checkpoint turn is invalid.")
        turn_input = _turn_input_messages(
            ancestry[0],
            human_message_id=human_message.id,
            replacement_human_content=replacement_human_content,
        )
        base: CanonicalCheckpointRef | None = None
        for checkpoint in ancestry[1:]:
            if checkpoint.ref.turn_id == turn_id:
                continue
            if not checkpoint_ends_with_ai_message(checkpoint.value):
                raise CanonicalCheckpointError(
                    "Unanswered turn checkpoint predecessor is invalid."
                )
            base = checkpoint.ref
            break
        if base is None and not allow_clean_root:
            raise CanonicalCheckpointError(
                "Checkpoint ancestry is truncated before the unanswered turn."
            )
        return CheckpointTurnReplay(base=base, messages=tuple(turn_input))

    async def delete_thread(self, thread_id: UUID) -> None:
        """Delete the namespaced LangGraph checkpoint history for an app thread."""

        from app.chat.agent.runtime_config import PDF_CHAT_CHECKPOINT_NS

        await self.checkpointer.adelete_thread(f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}")

    async def _load_canonical_head(
        self,
        *,
        thread_id: UUID,
        ref: CanonicalCheckpointRef,
    ) -> ParsedCheckpoint:
        async for checkpoint in iter_checkpoint_ancestry(
            checkpointer=self.checkpointer,
            thread_id=thread_id,
            head_checkpoint_id=ref.checkpoint_id,
        ):
            self._validate_canonical_head(
                expected_ref=ref,
                checkpoint=checkpoint,
            )
            return checkpoint
        raise CanonicalCheckpointError(
            f"Canonical checkpoint {ref.checkpoint_id} is unavailable."
        )

    @staticmethod
    def _validate_canonical_head(
        *,
        expected_ref: CanonicalCheckpointRef,
        checkpoint: ParsedCheckpoint,
    ) -> None:
        if checkpoint.ref.checkpoint_id != expected_ref.checkpoint_id:
            raise CanonicalCheckpointError("Canonical checkpoint id is invalid.")
        if checkpoint.ref.turn_id != expected_ref.turn_id:
            raise CanonicalCheckpointError("Canonical checkpoint turn is invalid.")
        if (
            checkpoint.ref.producer_assistant_run_id
            != expected_ref.producer_assistant_run_id
        ):
            raise CanonicalCheckpointError("Canonical checkpoint producer is invalid.")
        if not checkpoint_ends_with_ai_message(checkpoint.value):
            raise CanonicalCheckpointError(
                "Canonical checkpoint does not end with an assistant message."
            )

    async def _checkpoint_after_assistant_turn(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        assistant_run_id: UUID,
    ) -> CheckpointTuple | None:
        """Discover a completed head using fixed application-owned saver metadata."""

        config = pdf_chat_agent_config(str(thread_id))
        metadata_filter = {
            CHAT_TURN_ID_METADATA_KEY: str(turn_id),
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(assistant_run_id),
        }
        # Saver listings are newest-first. Continue past matching intermediate
        # tool supersteps until a completed AI-ending checkpoint is found.
        async for checkpoint in self.checkpointer.alist(
            config,
            filter=metadata_filter,
        ):
            if checkpoint_ends_with_ai_message(checkpoint):
                return checkpoint
        return None


def _listed_checkpoint_id(checkpoint: CheckpointTuple) -> str:
    configurable = checkpoint.config.get("configurable")
    if not isinstance(configurable, Mapping):
        raise CanonicalCheckpointError("Checkpoint config is invalid.")
    checkpoint_id = configurable.get("checkpoint_id")
    if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
        raise CanonicalCheckpointError("Checkpoint id is invalid.")
    return checkpoint_id


def _turn_input_messages(
    checkpoint: ParsedCheckpoint,
    *,
    human_message_id: UUID,
    replacement_human_content: str | None = None,
) -> list[BaseMessage]:
    channel_values = checkpoint.value.checkpoint.get("channel_values")
    if not isinstance(channel_values, Mapping):
        raise CanonicalCheckpointError("Checkpoint channel values are invalid.")
    messages = channel_values.get("messages")
    if not isinstance(messages, list) or not all(
        isinstance(message, BaseMessage) for message in messages
    ):
        raise CanonicalCheckpointError("Checkpoint messages are invalid.")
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
    if not turn_input or not isinstance(turn_input[-1], HumanMessage):
        raise CanonicalCheckpointError("Checkpoint turn input is invalid.")
    if replacement_human_content is not None:
        turn_input[-1] = turn_input[-1].model_copy(
            update={"content": replacement_human_content}, deep=True
        )
    return turn_input


@dataclass(frozen=True, slots=True)
class CheckpointTurnReplay:
    base: CanonicalCheckpointRef | None
    messages: tuple[BaseMessage, ...]


__all__ = ["CheckpointTurnReplay", "PdfChatCheckpointHistory"]
