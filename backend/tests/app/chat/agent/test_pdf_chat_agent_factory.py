from __future__ import annotations

from typing import cast

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.agent.pdf_chat as pdf_chat_module
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.core.config import get_settings
from tests.app.chat_agent_helpers import EchoChatModel, create_test_pdf_chat_agent
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


_INERT_SESSION_FACTORY = cast(async_sessionmaker[AsyncSession], object())


async def test_create_pdf_chat_agent_delegates_to_langchain_create_agent(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}
    sentinel = object()

    def fake_create_agent(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(pdf_chat_module, "create_agent", fake_create_agent)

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
        "list_project_documents",
        "retrieve_project_context",
        "statement_search",
        "read_file",
        "external_source_search",
        "external_source_fetch",
        "arxiv_search",
        "arxiv_read",
        "invalid_tool",
    }


def test_internal_compiler_accepts_fixed_model_resolver(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}
    sentinel = object()
    explicit_model = EchoChatModel()

    def fake_create_agent(**kwargs):
        captured.update(kwargs)
        return sentinel

    def fail_create_chat_model(**kwargs):
        raise AssertionError("BaseChatModel injection should bypass create_chat_model")

    monkeypatch.setattr(pdf_chat_module, "create_agent", fake_create_agent)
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
