from __future__ import annotations

from uuid import uuid4

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.tool.read_file import (
    DOCUMENT_TEXT_UNAVAILABLE_MESSAGE,
    DocumentTextUnavailableError,
)
from app.chat.context.current_pdf import CurrentPdfContext

from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)


async def test_agent_can_correct_semantically_invalid_retrieval_arguments(
    monkeypatch,
) -> None:
    document_id = uuid4()

    async def retrieve_context(**kwargs):
        assert kwargs["document_id"] == str(document_id)
        return [], {"sources": []}

    async def authorize_tools(tools, **_kwargs):
        return list(tools)

    monkeypatch.setattr(
        "app.chat.agent.tool.registration.retrieve_project_context_impl",
        retrieve_context,
    )
    monkeypatch.setattr(
        "app.chat.agent.external_source_authorization.authorized_model_tools",
        authorize_tools,
    )

    class CorrectingToolChatModel(ScriptedToolChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if self.i == 1:
                assert any(
                    isinstance(message, ToolMessage)
                    and message.status == "error"
                    and "scope='document' requires document_id" in message.content
                    for message in messages
                )
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )

    model = CorrectingToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_project_context",
                        "args": {"query": "Gysin map", "scope": "document"},
                        "id": "call-invalid-retrieve",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_project_context",
                        "args": {
                            "query": "Gysin map",
                            "scope": "document",
                            "document_id": str(document_id),
                        },
                        "id": "call-corrected-retrieve",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Recovered after correcting the tool arguments."),
        ]
    )
    agent = create_test_pdf_chat_agent(
        model=model,
        checkpointer=create_memory_checkpointer(),
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Explain the Gysin map")]},
        config={"configurable": {"thread_id": "recover-invalid-retrieval"}},
        context=_pdf_chat_model_call_context(
            project_id=str(uuid4()),
            current_pdf=CurrentPdfContext(document_id=str(document_id)),
        ),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert [(message.name, message.status) for message in tool_messages] == [
        ("retrieve_project_context", "error"),
        ("retrieve_project_context", "success"),
    ]
    assert result["messages"][-1].content == (
        "Recovered after correcting the tool arguments."
    )


async def test_agent_returns_safe_schema_guidance_before_recovering(
    monkeypatch,
) -> None:
    private_value = "private-argument-sentinel"

    async def authorize_tools(tools, **_kwargs):
        return list(tools)

    async def unexpected_read(**_kwargs):
        pytest.fail("schema-invalid arguments reached read_file")

    monkeypatch.setattr(
        "app.chat.agent.external_source_authorization.authorized_model_tools",
        authorize_tools,
    )
    monkeypatch.setattr(
        "app.chat.agent.tool.registration.read_file_with_sources_impl",
        unexpected_read,
    )

    class CorrectingModel(ScriptedToolChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if self.i == 1:
                errors = [
                    message
                    for message in messages
                    if isinstance(message, ToolMessage) and message.status == "error"
                ]
                assert len(errors) == 1
                error = errors[0]
                assert error.name == "read_file"
                assert error.tool_call_id == "call-schema-invalid-read"
                content = str(error.content)
                assert "Invalid arguments for read_file" in content
                assert len(content) <= 200
                assert private_value not in content
                assert "Field required" not in content
                assert "validation error" not in content
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )

    agent = create_test_pdf_chat_agent(
        model=CorrectingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_file",
                            "args": {"private": private_value},
                            "id": "call-schema-invalid-read",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Recovered after schema correction."),
            ]
        ),
        checkpointer=create_memory_checkpointer(),
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Read the project document")]},
        config={"configurable": {"thread_id": "schema-invalid-read"}},
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
    )

    assert result["messages"][-1].content == "Recovered after schema correction."


async def test_agent_guides_recovery_when_document_text_is_unavailable(
    monkeypatch,
) -> None:
    async def authorize_tools(tools, **_kwargs):
        return list(tools)

    async def unavailable_read(**_kwargs):
        raise DocumentTextUnavailableError(DOCUMENT_TEXT_UNAVAILABLE_MESSAGE)

    monkeypatch.setattr(
        "app.chat.agent.external_source_authorization.authorized_model_tools",
        authorize_tools,
    )
    monkeypatch.setattr(
        "app.chat.agent.tool.registration.read_file_with_sources_impl",
        unavailable_read,
    )

    class CorrectingModel(ScriptedToolChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if self.i == 1:
                errors = [
                    message
                    for message in messages
                    if isinstance(message, ToolMessage) and message.status == "error"
                ]
                assert len(errors) == 1
                content = str(errors[0].content)
                assert "another project document" in content
                assert "text-unavailable caveat" in content
                assert len(content) <= 200
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )

    document_id = str(uuid4())
    agent = create_test_pdf_chat_agent(
        model=CorrectingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_file",
                            "args": {"document_id": document_id},
                            "id": "call-unavailable-document",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Recovered from unavailable document text."),
            ]
        ),
        checkpointer=create_memory_checkpointer(),
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Read this project document")]},
        config={"configurable": {"thread_id": "unavailable-document-text"}},
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
    )

    assert result["messages"][-1].content == (
        "Recovered from unavailable document text."
    )


async def test_agent_lists_only_authorized_tools_for_unknown_name(monkeypatch) -> None:
    authorized_names = {
        "list_project_documents",
        "retrieve_project_context",
        "statement_search",
        "read_file",
    }
    unauthorized_names = {
        "external_source_search",
        "external_source_fetch",
        "arxiv_search",
        "arxiv_read",
    }

    async def authorize_tools(tools, **_kwargs):
        return [tool for tool in tools if tool.name in authorized_names]

    monkeypatch.setattr(
        "app.chat.agent.external_source_authorization.authorized_model_tools",
        authorize_tools,
    )

    class CorrectingModel(ScriptedToolChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if self.i == 1:
                errors = [
                    message
                    for message in messages
                    if isinstance(message, ToolMessage) and message.status == "error"
                ]
                assert len(errors) == 1
                assert errors[0].name == unknown_name
                content = str(errors[0].content)
                assert "Unknown tool" in content
                assert all(name in content for name in authorized_names)
                assert all(name not in content for name in unauthorized_names)
                assert "invalid_tool" not in content
                assert len(content) <= 200
            return super()._generate(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )

    unknown_name = "invented_" + "x" * 500
    agent = create_test_pdf_chat_agent(
        model=CorrectingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": unknown_name,
                            "args": {"query": "test"},
                            "id": "call-unknown",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Recovered from unknown tool."),
            ]
        ),
        checkpointer=create_memory_checkpointer(),
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use a tool")]},
        config={"configurable": {"thread_id": "native-unknown-tool"}},
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
    )

    assert result["messages"][-1].content == "Recovered from unknown tool."


async def test_agent_does_not_recover_unclassified_tool_defects(monkeypatch) -> None:
    defect = ValueError("tool implementation defect")

    async def authorize_tools(tools, **_kwargs):
        return list(tools)

    monkeypatch.setattr(
        "app.chat.agent.external_source_authorization.authorized_model_tools",
        authorize_tools,
    )

    @tool
    def defective_tool(query: str) -> str:
        """Exercise an unexpected tool implementation failure."""
        del query
        raise defect

    class DefectiveToolMiddleware(AgentMiddleware):
        tools = [defective_tool]

    model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "defective_tool",
                        "args": {"query": "theorem"},
                        "id": "call-defective",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    agent = create_test_pdf_chat_agent(
        model=model,
        checkpointer=create_memory_checkpointer(),
        middleware=[DefectiveToolMiddleware()],
    )

    with pytest.raises(ValueError) as exc_info:
        await agent.ainvoke(
            {"messages": [HumanMessage(content="Use the defective tool")]},
            config={"configurable": {"thread_id": "defective-tool-thread"}},
            context=_pdf_chat_model_call_context(project_id=str(uuid4())),
        )

    assert exc_info.value is defect
