"""Seed an independent conversation from one reconstructed completed state."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from uuid import UUID

from deepagents.middleware.summarization import (
    SUMMARIZATION_EVENT_KEY,
    SUMMARIZATION_SESSION_ID_KEY,
)
from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.graph import END, START

from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.pdf_chat import PdfChatAgent
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.checkpoints import CanonicalCheckpointError, CanonicalCheckpointRef
from app.chat.context.rendering import remap_annotation_context_sources


class PdfChatCheckpointForker:
    """Copy state values at a settled boundary, without source execution history."""

    def __init__(
        self, *, agent: PdfChatAgent, checkpoint_history: PdfChatCheckpointHistory
    ) -> None:
        self.agent = agent
        self.checkpoint_history = checkpoint_history

    async def fork_thread_at_assistant_turn(
        self,
        *,
        source_thread_id: UUID,
        target_thread_id: UUID,
        canonical_ref: CanonicalCheckpointRef,
        message_id_map: Mapping[UUID, UUID],
    ) -> CanonicalCheckpointRef:
        if source_thread_id == target_thread_id:
            raise CanonicalCheckpointError("A fork requires a distinct thread.")
        target_producer_id = message_id_map.get(canonical_ref.producer_assistant_run_id)
        if target_producer_id is None:
            raise CanonicalCheckpointError(
                "Canonical checkpoint producer is absent from the fork prefix."
            )
        source = await self.checkpoint_history.state_for_checkpoint(
            thread_id=source_thread_id, ref=canonical_ref
        )
        if source.next or source.tasks:
            raise CanonicalCheckpointError("A fork requires a settled response.")

        values = deepcopy(dict(source.values))
        messages: list[BaseMessage] = values["messages"]
        message_ids = {
            str(source): str(target) for source, target in message_id_map.items()
        }
        for message in messages:
            if message.id in message_ids:
                message.id = message_ids[message.id]
            if isinstance(message, SystemMessage) and isinstance(message.content, str):
                message.content = remap_annotation_context_sources(
                    message.content, message_id_map
                )

        config = pdf_chat_agent_config(
            str(target_thread_id),
            turn_id=str(canonical_ref.turn_id),
            assistant_run_id=str(target_producer_id),
        )
        # START writes the graph's input channels (messages and files), leaving
        # private execution counters behind. END consumes the scheduled work
        # without executing a model, tool, or middleware hook.
        seeded = await self.agent.aupdate_state(config, values, as_node=START)
        # Native summary state is private, so START intentionally omits it.
        # Seed only these continuity fields through the model writer; copying
        # execution counters would make a new fork inherit spent run limits.
        if values.get(SUMMARIZATION_EVENT_KEY) is not None:
            summary = values[SUMMARIZATION_EVENT_KEY]["summary_message"]
            if isinstance(summary.content, str):
                summary.content = remap_annotation_context_sources(
                    summary.content, message_id_map
                )
            seeded = await self.agent.aupdate_state(
                {**config, **seeded},
                {
                    SUMMARIZATION_EVENT_KEY: values[SUMMARIZATION_EVENT_KEY],
                    SUMMARIZATION_SESSION_ID_KEY: values[SUMMARIZATION_SESSION_ID_KEY],
                },
                as_node="model",
            )
        completed = await self.agent.aupdate_state(
            {**config, **seeded}, None, as_node=END
        )
        configurable = completed.get("configurable")
        assert configurable is not None
        return CanonicalCheckpointRef(
            checkpoint_id=configurable["checkpoint_id"],
            turn_id=canonical_ref.turn_id,
            producer_assistant_run_id=target_producer_id,
        )


__all__ = ["PdfChatCheckpointForker"]
