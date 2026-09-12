"""Exercise framework file state through the production graph assembly."""

from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.chat.agent.checkpointer import create_memory_checkpointer
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)


def call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


async def test_internal_files_survive_checkpoint_resume_and_subagent_context(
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
            call(
                "task",
                {
                    "description": "Save working material",
                    "subagent_type": "general-purpose",
                },
                "delegate",
            ),
            call(
                "write_file",
                {"file_path": "/scratch/work.md", "content": "Working material"},
                "save",
            ),
            AIMessage(content="Saved working material."),
            AIMessage(content="Ready."),
            call("read_file", {"file_path": "/scratch/work.md"}, "reopen"),
            AIMessage(content="Reopened."),
        ]
    )
    checkpointer = create_memory_checkpointer()
    agent = create_test_pdf_chat_agent(model=model, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": str(uuid4())}}
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    await agent.ainvoke(
        {"messages": [HumanMessage(content="Prepare working material")]},
        config,
        context=context,
    )
    snapshot = await agent.aget_state(config)
    assert "/scratch/work.md" in snapshot.values["files"]
    assert all(not path.startswith("/notes/") for path in snapshot.values["files"])
    stored = await checkpointer.aget_tuple(snapshot.config)
    assert stored is not None
    # The application's fork reader copies raw checkpoint values. Working files
    # must be present there even before a framework periodic delta snapshot.
    assert "/scratch/work.md" in stored.checkpoint["channel_values"]["files"]

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Read it again")]},
        snapshot.config,
        context=_pdf_chat_model_call_context(project_id=context["project_id"]),
    )
    reopened = next(
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "reopen"
    )
    assert "Working material" in reopened.content


async def test_large_human_context_is_offloaded_and_readable(monkeypatch):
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
            if self.i == 0:
                human = next(
                    message for message in messages if isinstance(message, HumanMessage)
                )
                path = human.additional_kwargs["lc_evicted_to"]
                assert path.startswith("/conversation_history/")
                assert len(human.content) < len(content)
                self.responses[0] = call(
                    "read_file",
                    {"file_path": path, "offset": 7_999, "limit": 1},
                    "tail",
                )
            return super()._generate(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )

    agent = create_test_pdf_chat_agent(
        model=ReadOffloadedContextModel(
            responses=[AIMessage(content=""), AIMessage(content="Done.")]
        ),
        checkpointer=create_memory_checkpointer(),
    )
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content=content)]},
        {"configurable": {"thread_id": str(uuid4())}},
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
    )
    (path,) = result["files"]
    assert path.startswith("/conversation_history/")
    (read_result,) = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert "Available internal evidence." in read_result.content
