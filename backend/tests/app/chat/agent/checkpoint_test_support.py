from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.outputs import ChatResult
from langgraph.checkpoint.base import BaseCheckpointSaver
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.runtime_config import (
    pdf_chat_agent_config,
)
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.context.types import PdfChatModelCallContext
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from tests.app.chat_agent_helpers import (
    EchoChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)
from tests.app.chat_message_test_support import synthetic_chat_message_storage_fields


def create_test_checkpoint_history(
    *, checkpointer: BaseCheckpointSaver
) -> PdfChatCheckpointHistory:
    """Read persisted state with the same compiled schema as test invocations."""

    return PdfChatCheckpointHistory(
        agent=create_test_pdf_chat_agent(
            model=EchoChatModel(), checkpointer=checkpointer
        ),
        checkpointer=checkpointer,
    )


class _ApplicationIdentityEchoChatModel(EchoChatModel):
    assistant_message_id: str

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        result = super()._generate(
            messages,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )
        result.generations[0].message.id = self.assistant_message_id
        return result


def _chat_context() -> PdfChatModelCallContext:
    return _pdf_chat_model_call_context(
        project_id=str(uuid4()),
        correlation_request_id="req_checkpoint_history_test",
    )


async def _run_turn(
    checkpointer: BaseCheckpointSaver,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    thread_id: str,
    turn_id: str,
    content: str,
    message_id: str | None = None,
    checkpoint_id: str | None = None,
    assistant_run_id: str | None = None,
) -> None:
    model = (
        _ApplicationIdentityEchoChatModel(assistant_message_id=assistant_run_id)
        if assistant_run_id is not None
        else EchoChatModel()
    )
    agent = create_test_pdf_chat_agent(
        model=model,
        checkpointer=checkpointer,
        session_factory=session_factory,
    )
    await agent.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content=content,
                    id=message_id or str(uuid4()),
                )
            ]
        },
        config=pdf_chat_agent_config(
            thread_id,
            checkpoint_id=checkpoint_id,
            turn_id=turn_id,
            assistant_run_id=assistant_run_id,
        ),
        context=_chat_context(),
    )


async def _checkpoint_messages(
    checkpointer: BaseCheckpointSaver,
    *,
    thread_id: str,
    checkpoint_id: str,
) -> list[BaseMessage]:
    state = await create_test_checkpoint_history(
        checkpointer=checkpointer
    ).agent.aget_state(pdf_chat_agent_config(thread_id, checkpoint_id=checkpoint_id))
    messages = state.values["messages"]
    assert isinstance(messages, list)
    return [message for message in messages if isinstance(message, BaseMessage)]


def _assistant_row(
    *,
    thread_id: UUID,
    turn_id: UUID,
    assistant_id: UUID,
    checkpoint_id: str,
) -> ChatMessage:
    return ChatMessage(
        id=assistant_id,
        thread_id=thread_id,
        role=ChatMessageRole.ai,
        **synthetic_chat_message_storage_fields(
            message_id=assistant_id,
            role=ChatMessageRole.ai,
            content="answer",
        ),
        turn_id=turn_id,
        metadata_json={"checkpoint_id": checkpoint_id},
    )
