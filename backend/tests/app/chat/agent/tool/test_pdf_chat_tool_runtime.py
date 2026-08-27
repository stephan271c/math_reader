from __future__ import annotations

from typing import cast
from uuid import uuid4

import pytest
from langchain.tools import ToolRuntime
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.runtime import PdfChatToolRuntime
from app.chat.context.types import PdfChatModelCallContext
from tests.app.chat_agent_helpers import _pdf_chat_model_call_context


_INERT_SESSION_FACTORY = cast(async_sessionmaker[AsyncSession], object())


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


def test_pdf_chat_tool_runtime_requires_context() -> None:
    with pytest.raises(ValueError, match="require runtime context"):
        PdfChatToolRuntime.from_langchain(
            _langchain_tool_runtime(None),
            session_factory=_INERT_SESSION_FACTORY,
        )


def test_pdf_chat_tool_runtime_rejects_malformed_project_id() -> None:
    with pytest.raises(ValueError, match="badly formed hexadecimal UUID string"):
        PdfChatToolRuntime.from_langchain(
            _langchain_tool_runtime(
                _pdf_chat_model_call_context(project_id="not-a-project-uuid")
            ),
            session_factory=_INERT_SESSION_FACTORY,
        )


def test_pdf_chat_tool_runtime_requires_response_scoped_citation_refs() -> None:
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    del context["externalSourceCitationRefs"]

    with pytest.raises(RuntimeError, match="response-scoped external-source"):
        PdfChatToolRuntime.from_langchain(
            _langchain_tool_runtime(context),
            session_factory=_INERT_SESSION_FACTORY,
        )


def test_pdf_chat_tool_runtime_requires_response_scoped_read_sources() -> None:
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    del context["readFileSources"]

    with pytest.raises(RuntimeError, match="response-scoped read-file"):
        PdfChatToolRuntime.from_langchain(
            _langchain_tool_runtime(context),
            session_factory=_INERT_SESSION_FACTORY,
        )


def test_pdf_chat_tool_runtime_exposes_parsed_project_id() -> None:
    project_id = uuid4()
    context = _pdf_chat_model_call_context(project_id=str(project_id))

    runtime = PdfChatToolRuntime.from_langchain(
        _langchain_tool_runtime(context),
        session_factory=_INERT_SESSION_FACTORY,
    )

    assert runtime.context is context
    assert runtime.project_id == project_id
    assert runtime.session_factory is _INERT_SESSION_FACTORY
    assert runtime.tool_call_id == "call-runtime"
    assert (
        runtime.external_source_citation_refs is context["externalSourceCitationRefs"]
    )
    assert runtime.read_file_sources is context["readFileSources"]
