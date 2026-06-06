from __future__ import annotations

from typing import Any
from uuid import uuid4

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

import app.chat.agent.pdf_chat as pdf_chat_module
from app.chat.agent.chat_model import (
    EchoChatModel,
)
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.context.types import PdfChatContext
from app.chat.agent.pdf_chat import create_pdf_chat_agent


from tests.app.chat_agent_helpers import ScriptedToolChatModel, _pdf_chat_context


def test_create_pdf_chat_agent_delegates_to_langchain_create_agent(monkeypatch) -> None:
    captured: dict[str, object] = {}
    sentinel = object()

    def fake_create_agent(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(pdf_chat_module, "create_agent", fake_create_agent)

    result = pdf_chat_module.create_pdf_chat_agent()

    assert result is sentinel
    assert isinstance(captured["model"], EchoChatModel)
    assert {tool.name for tool in captured["tools"]} == {
        "list_project_documents",
        "retrieve_project_context",
        "statement_search",
        "read_file",
        "invalid_tool",
    }
    middleware_names = {item.__class__.__name__ for item in captured["middleware"]}
    assert "ModelCallLimitMiddleware" in middleware_names
    assert "ToolCallLimitMiddleware" in middleware_names
    assert "HideSafetyToolsMiddleware" in middleware_names
    assert "PatchToolCallsMiddleware" in middleware_names
    assert "RepeatedToolCallMiddleware" in middleware_names
    assert "ToolCallNameRepairMiddleware" in middleware_names
    assert "FlattenSystemMessagesMiddleware" not in middleware_names
    assert captured["context_schema"] is PdfChatContext
    assert captured["name"] == "pdf_chat"


async def test_pdf_chat_agent_preserves_system_messages_before_model_call() -> None:
    captured_messages: list[Any] = []

    class CapturingChatModel(ScriptedToolChatModel):
        def _generate(
            self,
            messages,
            stop=None,
            run_manager=None,
            **kwargs,
        ):
            captured_messages.extend(messages)
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )

    agent = create_pdf_chat_agent(
        model=CapturingChatModel(responses=[AIMessage(content="Done.")]),
        checkpointer=create_memory_checkpointer(),
    )

    await agent.ainvoke(
        {
            "messages": [
                SystemMessage(content="<reading_position>Page 3</reading_position>"),
                SystemMessage(
                    content="<active_selection>Theorem text</active_selection>"
                ),
                HumanMessage(content="Explain this"),
            ]
        },
        config={"configurable": {"thread_id": "flatten-system-thread"}},
        context=_pdf_chat_context(project_id=str(uuid4())),
    )

    system_messages = [
        message for message in captured_messages if isinstance(message, SystemMessage)
    ]
    assert len(system_messages) == 2
    assert "You are an expert assistant" not in str(system_messages[0].content)
    assert "<reading_position>Page 3</reading_position>" in str(
        system_messages[0].content
    )
    assert "<active_selection>Theorem text</active_selection>" in str(
        system_messages[1].content
    )
    assert [type(message) for message in captured_messages] == [
        SystemMessage,
        SystemMessage,
        HumanMessage,
    ]


async def test_pdf_chat_agent_keeps_initial_and_later_system_messages_separate() -> (
    None
):
    captured_calls: list[list[Any]] = []

    class CapturingChatModel(ScriptedToolChatModel):
        def _generate(
            self,
            messages,
            stop=None,
            run_manager=None,
            **kwargs,
        ):
            captured_calls.append(list(messages))
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )

    agent = create_pdf_chat_agent(
        model=CapturingChatModel(
            responses=[
                AIMessage(content="First answer."),
                AIMessage(content="Second answer."),
            ]
        ),
        checkpointer=create_memory_checkpointer(),
    )
    config = {"configurable": {"thread_id": "preserve-system-thread"}}

    await agent.ainvoke(
        {
            "messages": [
                SystemMessage(
                    content="Base prompt\n\n<active_selection>Initial</active_selection>"
                ),
                HumanMessage(content="Explain this"),
            ]
        },
        config=config,
        context=_pdf_chat_context(project_id=str(uuid4())),
    )
    await agent.ainvoke(
        {
            "messages": [
                SystemMessage(
                    content="<reading_position>Later page</reading_position>"
                ),
                HumanMessage(content="Continue"),
            ]
        },
        config=config,
        context=_pdf_chat_context(project_id=str(uuid4())),
    )

    assert len(captured_calls) == 2
    second_call = captured_calls[1]
    system_messages = [
        message for message in second_call if isinstance(message, SystemMessage)
    ]
    assert len(system_messages) == 2
    assert "<active_selection>Initial</active_selection>" in str(
        system_messages[0].content
    )
    assert "<reading_position>Later page</reading_position>" in str(
        system_messages[1].content
    )
    assert "<reading_position>Later page</reading_position>" not in str(
        system_messages[0].content
    )
