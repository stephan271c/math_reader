from __future__ import annotations

from typing import cast

import pytest
from deepagents import create_deep_agent
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from app.chat.tool_contract import (
    TOOL_DESCRIPTIONS,
    TOOL_ARGUMENT_DESCRIPTIONS,
    external_search_description,
)
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.agent.pdf_chat as pdf_chat_module
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.core.config import get_settings
from tests.app.chat_agent_helpers import EchoChatModel, create_test_pdf_chat_agent
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


_INERT_SESSION_FACTORY = cast(async_sessionmaker[AsyncSession], object())


async def test_create_pdf_chat_agent_configures_application_filesystem(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    def capture_create_agent(**kwargs):
        captured.update(kwargs)
        return create_deep_agent(**kwargs)

    monkeypatch.setattr(pdf_chat_module, "create_deep_agent", capture_create_agent)

    checkpointer = create_memory_checkpointer()
    pdf_chat_module.create_pdf_chat_agent(
        checkpointer=checkpointer,
        session_factory=_INERT_SESSION_FACTORY,
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
    )

    compile_model = captured["model"]
    assert isinstance(compile_model, BaseChatModel)
    with pytest.raises(RuntimeError, match="admitted per-run model was not installed"):
        compile_model.invoke([HumanMessage(content="must not echo")])
    with pytest.raises(RuntimeError, match="admitted per-run model was not installed"):
        await compile_model.ainvoke([HumanMessage(content="must not echo")])
    assert {tool.name for tool in captured["tools"]} == {
        "search_project",
        "search_statements",
        "search_external_sources",
        "search_arxiv",
    }
    assert not captured.get("subagents")
    stack = captured["middleware"]
    filesystem = next(item for item in stack if isinstance(item, FilesystemMiddleware))
    assert {tool.name for tool in filesystem.tools} == {
        "ls",
        "read_file",
        "write_file",
        "edit_file",
    }
    assert sum(item.name == "SummarizationMiddleware" for item in stack) == 1
    assert sum(item.name == "PatchToolCallsMiddleware" for item in stack) == 1


def test_internal_compiler_accepts_fixed_model_resolver(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}
    explicit_model = EchoChatModel()

    def capture_create_agent(**kwargs):
        captured.update(kwargs)
        return create_deep_agent(**kwargs)

    def fail_create_chat_model(**kwargs):
        raise AssertionError("BaseChatModel injection should bypass create_chat_model")

    monkeypatch.setattr(pdf_chat_module, "create_deep_agent", capture_create_agent)
    monkeypatch.setattr(pdf_chat_module, "create_chat_model", fail_create_chat_model)

    create_test_pdf_chat_agent(
        model=explicit_model,
        checkpointer=create_memory_checkpointer(),
        session_factory=_INERT_SESSION_FACTORY,
    )

    assert isinstance(captured["model"], pdf_chat_module._UnresolvedPdfChatModel)


def test_production_builder_requires_checkpointer() -> None:
    with pytest.raises(TypeError, match="checkpointer"):
        pdf_chat_module.create_pdf_chat_agent(  # type: ignore[call-arg]
            session_factory=_INERT_SESSION_FACTORY,
            settings=get_settings(),
            embedding_runtime=StubEmbeddingRuntime(),
        )


async def test_final_model_binding_has_exact_application_contract(
    session_factory,
) -> None:
    bindings = []

    class CaptureBoundTools(ScriptedToolChatModel):
        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            bindings.append(
                [convert_to_openai_tool(item)["function"] for item in tools]
            )
            return self

    agent = create_test_pdf_chat_agent(
        model=CaptureBoundTools(responses=[AIMessage(content="Answer in chat.")]),
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )
    await agent.ainvoke(
        {"messages": [HumanMessage(content="Hello")]},
        config={"configurable": {"thread_id": "application-tool-contract"}},
        context=_pdf_chat_model_call_context(
            project_id="00000000-0000-0000-0000-000000000001"
        ),
    )
    assert len(bindings) == 1
    bound = {item["name"]: item for item in bindings[0]}
    assert set(bound) == set(TOOL_DESCRIPTIONS)
    assert {item.name for item in await agent.context_tools()} == set(bound)
    node = agent._compiled_graph.get_graph().nodes["tools"].data
    # The internal safety recovery tools are deliberately not model-visible.
    assert not {
        "task",
        "grep",
        "write_todos",
        "read_source",
        "list_project_documents",
    } & set(node.tools_by_name)
    for name, schema in bound.items():
        expected_description = (
            external_search_description(("nlab", "stacks"))
            if name == "search_external_sources"
            else TOOL_DESCRIPTIONS[name]
        )
        assert schema["description"] == expected_description
        assert schema["parameters"]["additionalProperties"] is False
        for field, description in TOOL_ARGUMENT_DESCRIPTIONS[name].items():
            assert (
                schema["parameters"]["properties"][field]["description"] == description
            )
    descriptions = " ".join(item["description"] for item in bound.values())
    read_parameters = bound["read_file"]["parameters"]["properties"]
    assert "offset" not in read_parameters
    assert read_parameters["start_line"]["minimum"] == 1
    assert read_parameters["start_line"]["default"] == 1
    for generic in (
        "almost ALWAYS",
        "multimedia",
        "audio",
        "video",
        "offloading",
        "execute",
        "delegat",
        "zero-based",
        "one-based",
    ):
        assert generic not in descriptions
