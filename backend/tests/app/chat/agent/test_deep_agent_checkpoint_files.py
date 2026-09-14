"""Exercise framework file state through the production graph assembly."""

from uuid import uuid4

import pytest
from deepagents.backends import StateBackend
from deepagents.backends.utils import create_file_data
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime

from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.filesystem_middleware import PdfChatFilesystemMiddleware
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)


def call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


async def test_internal_history_files_survive_checkpoint_resume(
    monkeypatch,
):
    async def allow_tools(tools, **kwargs):
        return list(tools)

    monkeypatch.setattr(
        "app.chat.agent.external_source_authorization.authorized_model_tools",
        allow_tools,
    )
    model = ScriptedToolChatModel(
        responses=[
            AIMessage(content="Ready."),
            call(
                "read_file",
                {
                    "file_path": "/conversation_history/prior-context.md",
                    "start_line": 2,
                },
                "past-end",
            ),
            call(
                "read_file",
                {"file_path": "/conversation_history/prior-context.md"},
                "reopen",
            ),
            AIMessage(content="Reopened."),
        ]
    )
    checkpointer = create_memory_checkpointer()
    agent = create_test_pdf_chat_agent(model=model, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": str(uuid4())}}
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    await agent.ainvoke(
        {
            "messages": [HumanMessage(content="Use the saved conversation context")],
            "files": {
                "/conversation_history/prior-context.md": create_file_data(
                    "Working material"
                )
            },
        },
        config,
        context=context,
    )
    snapshot = await agent.aget_state(config)
    assert "/conversation_history/prior-context.md" in snapshot.values["files"]
    assert all(not path.startswith("/notes/") for path in snapshot.values["files"])
    stored = await checkpointer.aget_tuple(snapshot.config)
    assert stored is not None
    # The framework reconstructs working files from deltas between snapshots.
    assert "files" not in stored.checkpoint["channel_values"]

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Read it again")]},
        snapshot.config,
        context=_pdf_chat_model_call_context(project_id=context["project_id"]),
    )
    past_end = next(
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "past-end"
    )
    assert past_end.status == "error"
    assert "Start line 2" in past_end.content
    assert "offset" not in past_end.content
    reopened = next(
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "reopen"
    )
    assert reopened.status == "success"
    assert "Working material" in reopened.content


async def test_large_human_context_keeps_line_number_guidance_across_resume(
    monkeypatch,
):
    async def allow_tools(tools, **kwargs):
        return list(tools)

    monkeypatch.setattr(
        "app.chat.agent.external_source_authorization.authorized_model_tools",
        allow_tools,
    )
    content = "Available internal evidence.\n" * 8_000
    assert len(content) > 200_000

    class ReadOffloadedContextModel(ScriptedToolChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if self.i in {0, 2}:
                human = next(
                    message for message in messages if isinstance(message, HumanMessage)
                )
                path = human.additional_kwargs["lc_evicted_to"]
                assert path.startswith("/conversation_history/")
                assert len(human.content) < len(content)
                assert "read_file using start_line and limit" in human.content
                assert "offset and limit parameters" not in human.content
                self.responses[self.i] = call(
                    "read_file",
                    {"file_path": path, "start_line": 8_000, "limit": 1},
                    "tail" if self.i == 0 else "resumed-tail",
                )
            return super()._generate(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )

    agent = create_test_pdf_chat_agent(
        model=ReadOffloadedContextModel(
            responses=[
                AIMessage(content=""),
                AIMessage(content="Done."),
                AIMessage(content=""),
                AIMessage(content="Reopened."),
            ]
        ),
        checkpointer=create_memory_checkpointer(),
    )
    config = {"configurable": {"thread_id": str(uuid4())}}
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content=content)]},
        config,
        context=context,
    )
    (path,) = result["files"]
    assert path.startswith("/conversation_history/")
    assert result["files"][path]["content"] == content
    stored_human = next(
        message for message in result["messages"] if isinstance(message, HumanMessage)
    )
    assert stored_human.content == content
    assert stored_human.additional_kwargs["lc_evicted_to"] == path
    (read_result,) = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert "Available internal evidence." in read_result.content
    snapshot = await agent.aget_state(config)
    resumed = await agent.ainvoke(
        {"messages": [HumanMessage(content="Read the saved last line again.")]},
        snapshot.config,
        context=_pdf_chat_model_call_context(project_id=context["project_id"]),
    )
    resumed_read = next(
        message
        for message in resumed["messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "resumed-tail"
    )
    assert "Available internal evidence." in resumed_read.content
    assert resumed["files"] == result["files"]


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_eviction_notice_preserves_quoted_user_text_and_media(asynchronous):
    quoted = (
        "You can read the full content using the read_file tool with pagination "
        "(offset and limit parameters)."
    )
    original = HumanMessage(
        content=[
            {"type": "text", "text": f"Discuss this quoted documentation: {quoted}"},
            {"type": "image", "url": "https://example.test/figure.png"},
        ],
        additional_kwargs={"lc_evicted_to": "/conversation_history/quoted.md"},
    )
    request = ModelRequest(
        model=ScriptedToolChatModel(responses=[], profile={"image_inputs": True}),
        messages=[original],
        state={"messages": [original]},
        runtime=Runtime(context=None),
    )
    middleware = PdfChatFilesystemMiddleware(
        backend=StateBackend(), tools=["read_file"]
    )
    response = ModelResponse(result=[AIMessage(content="Read the saved context.")])
    original_content = original.model_dump()["content"]

    def observe(prepared):
        (visible,) = prepared.messages
        notice = visible.content_blocks[0]["text"]
        assert "read_file using start_line and limit" in notice
        assert (
            notice.count(quoted) == 1
        )  # The user's quoted text remains in its preview.
        assert visible.content_blocks[1:] == original.content_blocks[1:]
        assert visible.id == original.id
        assert visible.additional_kwargs == original.additional_kwargs
        return response

    if asynchronous:

        async def async_observe(prepared):
            return observe(prepared)

        result = await middleware.awrap_model_call(request, async_observe)
    else:
        result = middleware.wrap_model_call(request, observe)

    assert result is response
    assert request.messages[0] is original
    assert original.model_dump()["content"] == original_content
