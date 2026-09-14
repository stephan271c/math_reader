from __future__ import annotations

from uuid import uuid4

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.chat.agent.checkpointer import create_memory_checkpointer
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
        "app.chat.agent.tool.registration.search_project_impl",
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
                        "name": "search_project",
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
                        "name": "search_project",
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
        ("search_project", "error"),
        ("search_project", "success"),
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
        "app.chat.agent.project_files.backends.read_file_with_sources_impl",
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
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    async def authorize_tools(tools, **_kwargs):
        return list(tools)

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

    project_id, document_id = await app_factory.create_project_with_document()
    agent = create_test_pdf_chat_agent(
        model=CorrectingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_file",
                            "args": {"file_path": f"/documents/{document_id}.md"},
                            "id": "call-unavailable-document",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Recovered from unavailable document text."),
            ]
        ),
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Read this project document")]},
        config={"configurable": {"thread_id": "unavailable-document-text"}},
        context=_pdf_chat_model_call_context(project_id=str(project_id)),
    )

    assert result["messages"][-1].content == (
        "Recovered from unavailable document text."
    )


async def test_agent_lists_only_authorized_tools_for_unknown_name(monkeypatch) -> None:
    authorized_names = {
        "ls",
        "search_project",
        "search_statements",
        "read_file",
    }
    unauthorized_names = {
        "search_external_sources",
        "search_arxiv",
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


async def test_agent_lists_after_unknown_path_and_continues_from_read_result(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="Lecture notes",
        original_filename="geometry notes.pdf",
        ocr_markdown="First evidence line.\nSecond evidence line.",
    )
    document_path = f"/documents/{document_id}.md"

    class CorrectingReaderModel(ScriptedToolChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            last_result = next(
                (
                    message
                    for message in reversed(messages)
                    if isinstance(message, ToolMessage)
                ),
                None,
            )
            if self.i == 1:
                assert last_result.status == "error"
                assert "project" in last_result.content.lower()
            elif self.i == 2:
                assert last_result.name == "ls"
                assert document_path in last_result.content
            elif self.i == 3:
                assert "First evidence line." in last_result.content
                assert "start_line=1; end_line=1; next_line=2" in last_result.content
                assert "start_line=2)." in last_result.content
                assert "Second evidence line." not in last_result.content
            elif self.i == 4:
                assert "start_line=2; end_line=2; next_line=None" in last_result.content
                assert "\n\nSecond evidence line." in last_result.content
                assert "Continue with read_file" not in last_result.content
                assert "First evidence line." not in last_result.content
            return super()._generate(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )

    def read_message(call_id, file_path, **window):
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "read_file",
                    "args": {"file_path": file_path, **window},
                    "id": call_id,
                    "type": "tool_call",
                }
            ],
        )

    model = CorrectingReaderModel(
        responses=[
            read_message("missing", f"/documents/{uuid4()}.md"),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "ls", "args": {"path": "/documents/"}, "id": "list"}
                ],
            ),
            read_message("corrected", document_path, limit=1),
            read_message("continued", document_path, start_line=2, limit=200),
            AIMessage(content="The two evidence lines were read."),
        ]
    )
    agent = create_test_pdf_chat_agent(
        model=model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Read geometry notes.pdf, then continue.")]},
        config={"configurable": {"thread_id": "recover-filename-and-continue"}},
        context=_pdf_chat_model_call_context(project_id=str(project_id)),
    )
    assert [
        (message.name, message.status)
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ] == [
        ("read_file", "error"),
        ("ls", "success"),
        ("read_file", "success"),
        ("read_file", "success"),
    ]
