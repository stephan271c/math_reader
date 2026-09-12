from __future__ import annotations

from typing import cast

import pytest
from deepagents import create_deep_agent
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.agent.pdf_chat as pdf_chat_module
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.core.config import get_settings
from tests.app.chat_agent_helpers import EchoChatModel, create_test_pdf_chat_agent
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


_INERT_SESSION_FACTORY = cast(async_sessionmaker[AsyncSession], object())


async def test_create_pdf_chat_agent_configures_deep_agent_and_subagent_boundaries(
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
    for stack in (captured["middleware"], captured["subagents"][0]["middleware"]):
        filesystem = next(
            item for item in stack if isinstance(item, FilesystemMiddleware)
        )
        assert {tool.name for tool in filesystem.tools} == {
            "ls",
            "read_file",
            "write_file",
            "edit_file",
            "grep",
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

    assert captured["model"] is explicit_model


def test_production_builder_requires_checkpointer() -> None:
    with pytest.raises(TypeError, match="checkpointer"):
        pdf_chat_module.create_pdf_chat_agent(  # type: ignore[call-arg]
            session_factory=_INERT_SESSION_FACTORY,
            settings=get_settings(),
            embedding_runtime=StubEmbeddingRuntime(),
        )
