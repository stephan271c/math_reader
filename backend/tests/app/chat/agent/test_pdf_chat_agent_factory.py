from __future__ import annotations

import app.chat.agent.pdf_chat as pdf_chat_module
from app.chat.agent.chat_model import (
    EchoChatModel,
)
from app.chat.context.types import PdfChatModelCallContext


def test_create_pdf_chat_agent_delegates_to_langchain_create_agent(monkeypatch) -> None:
    captured: dict[str, object] = {}
    sentinel = object()

    def fake_create_agent(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(pdf_chat_module, "create_agent", fake_create_agent)

    result = pdf_chat_module.create_pdf_chat_agent()

    assert getattr(result, "_compiled_graph") is sentinel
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
    assert captured["context_schema"] is PdfChatModelCallContext
    assert captured["name"] == "pdf_chat"


def test_create_pdf_chat_agent_accepts_base_chat_model_injection(monkeypatch) -> None:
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

    result = pdf_chat_module.create_pdf_chat_agent(model=explicit_model)

    assert getattr(result, "_compiled_graph") is sentinel
    assert captured["model"] is explicit_model
