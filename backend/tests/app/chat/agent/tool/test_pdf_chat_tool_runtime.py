from __future__ import annotations

from uuid import uuid4

import pytest
from langchain.tools import ToolRuntime

from app.chat.agent.tool.runtime import PdfChatToolRuntime
from app.chat.context.types import PdfChatModelCallContext
from tests.app.chat_agent_helpers import _pdf_chat_model_call_context


def _langchain_tool_runtime(
    context: PdfChatModelCallContext | None,
) -> ToolRuntime[PdfChatModelCallContext]:
    return ToolRuntime(
        state={},
        context=context,
        config={},
        stream_writer=lambda _: None,
        tool_call_id="call-runtime",
        store=None,
    )


def test_pdf_chat_tool_runtime_requires_context(session_factory) -> None:
    with pytest.raises(ValueError, match="require runtime context"):
        PdfChatToolRuntime.from_langchain(
            _langchain_tool_runtime(None),
            session_factory_provider=lambda: session_factory,
        )


def test_pdf_chat_tool_runtime_rejects_malformed_project_id(session_factory) -> None:
    with pytest.raises(ValueError, match="badly formed hexadecimal UUID string"):
        PdfChatToolRuntime.from_langchain(
            _langchain_tool_runtime(
                _pdf_chat_model_call_context(project_id="not-a-project-uuid")
            ),
            session_factory_provider=lambda: session_factory,
        )


def test_pdf_chat_tool_runtime_exposes_parsed_project_id(session_factory) -> None:
    project_id = uuid4()
    context = _pdf_chat_model_call_context(project_id=str(project_id))

    runtime = PdfChatToolRuntime.from_langchain(
        _langchain_tool_runtime(context),
        session_factory_provider=lambda: session_factory,
    )

    assert runtime.context is context
    assert runtime.project_id == project_id
    assert runtime.session_factory is session_factory
    assert runtime.tool_call_id == "call-runtime"
