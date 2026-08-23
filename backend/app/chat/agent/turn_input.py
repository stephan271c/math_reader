"""Normalize HTTP chat turns into LangGraph message inputs.

The initial turn owns the durable system prompt. Later turns add only generated
context plus the current human message so checkpoint replay keeps one base
prompt.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol
from uuid import UUID

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.agent.prompt import build_pdf_chat_system_prompt
from app.chat.context.checkpoint_context import (
    CHECKPOINT_CONTEXT_FACTS_KEY,
    CheckpointContextFacts,
)
from app.chat.context.types import PreparedPdfChatContext


class GeneratedContextContent(Protocol):
    @property
    def content(self) -> str: ...


def build_pdf_turn_agent_input(
    *,
    human_message_id: UUID,
    human_content: str,
    generated_context_drafts: Sequence[GeneratedContextContent],
    chat_context: PreparedPdfChatContext,
    is_initial_turn: bool,
    checkpoint_context_facts: CheckpointContextFacts | None = None,
) -> PdfTurnAgentInput:
    """Build the LangGraph input payload for one normalized chat turn."""
    agent_messages = (
        _build_initial_turn_agent_messages(
            human_message_id=human_message_id,
            human_content=human_content,
            generated_context_drafts=generated_context_drafts,
            chat_context=chat_context,
            checkpoint_context_facts=checkpoint_context_facts,
        )
        if is_initial_turn
        else build_current_turn_agent_messages_from_drafts(
            human_message_id=human_message_id,
            human_content=human_content,
            generated_context_drafts=generated_context_drafts,
            checkpoint_context_facts=checkpoint_context_facts,
        )
    )
    return {"messages": agent_messages}


def build_current_turn_agent_messages_from_drafts(
    *,
    human_message_id: UUID,
    human_content: str,
    generated_context_drafts: Sequence[GeneratedContextContent],
    checkpoint_context_facts: CheckpointContextFacts | None = None,
) -> list[BaseMessage]:
    """Build non-initial turn messages without reinserting the base prompt."""
    agent_messages: list[BaseMessage] = []
    generated_context = join_generated_context_drafts(generated_context_drafts)
    if generated_context is not None:
        agent_messages.append(SystemMessage(content=generated_context))
    agent_messages.append(
        HumanMessage(
            content=human_content,
            id=str(human_message_id),
            response_metadata=(
                {}
                if checkpoint_context_facts is None
                else {
                    CHECKPOINT_CONTEXT_FACTS_KEY: checkpoint_context_facts.to_metadata()
                }
            ),
        )
    )
    return agent_messages


def join_generated_context_drafts(
    generated_context_drafts: Sequence[GeneratedContextContent],
) -> str | None:
    content = "\n\n".join(draft.content for draft in generated_context_drafts)
    return content or None


def _build_initial_turn_agent_messages(
    *,
    human_message_id: UUID,
    human_content: str,
    generated_context_drafts: Sequence[GeneratedContextContent],
    chat_context: PreparedPdfChatContext,
    checkpoint_context_facts: CheckpointContextFacts | None,
) -> list[BaseMessage]:
    # Preserve the existing initial checkpoint shape: one SystemMessage contains
    # the base PDF prompt plus the generated context for the first human turn.
    # This remains incompatible with older checkpoints whose base prompt was
    # injected by middleware instead of included in initial turn state.
    system_prompt_chunks = [build_pdf_chat_system_prompt(chat_context)]
    generated_context = join_generated_context_drafts(generated_context_drafts)
    if generated_context is not None:
        system_prompt_chunks.append(generated_context)
    return [
        SystemMessage(content="\n\n".join(system_prompt_chunks)),
        HumanMessage(
            content=human_content,
            id=str(human_message_id),
            response_metadata=(
                {}
                if checkpoint_context_facts is None
                else {
                    CHECKPOINT_CONTEXT_FACTS_KEY: checkpoint_context_facts.to_metadata()
                }
            ),
        ),
    ]


__all__ = [
    "build_current_turn_agent_messages_from_drafts",
    "build_pdf_turn_agent_input",
    "join_generated_context_drafts",
]
