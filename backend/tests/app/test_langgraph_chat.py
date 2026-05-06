from __future__ import annotations

from uuid import UUID

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_litellm import ChatLiteLLM
from langgraph.checkpoint.memory import MemorySaver
from litellm.utils import get_optional_params
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.langgraph.chat_model import create_chat_model
from app.langgraph.pdf_chat import create_pdf_chat_agent
from app.langgraph.tools import (
    list_scope_documents_impl,
    resolve_active_selection_impl,
)
from app.langgraph.scope import extract_scope
from app.langgraph.types import PdfChatContext, SelectionInput
from app.models.document import Document, DocumentArtifact, DocumentChunk
from app.models.enums import DocumentStatus
from app.services.embedding import embed_query


class ScriptedToolChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs) -> Runnable:
        del tools, tool_choice, kwargs
        return self


def _pdf_chat_context(
    *,
    project_id: str,
    document_ids: list[str],
    selection: SelectionInput | None = None,
    agent_model: str | None = None,
    agent_api_key: str | None = None,
    agent_provider: str | None = None,
    agent_base_url: str | None = None,
) -> PdfChatContext:
    return {
        "project_id": project_id,
        "document_ids": document_ids,
        "selection": selection,
        "agentModel": agent_model,
        "agentApiKey": agent_api_key,
        "agentProvider": agent_provider,
        "agentBaseUrl": agent_base_url,
    }


async def _seed_ready_document(session_factory, document_id: str) -> None:
    async with session_factory() as session:
        document = await session.scalar(
            select(Document)
            .options(selectinload(Document.artifact), selectinload(Document.chunks))
            .where(Document.id == UUID(document_id))
        )
        assert document is not None
        document.status = DocumentStatus.ocr_ready
        artifact = document.artifact
        if artifact is None:
            artifact = DocumentArtifact(document_id=document.id)
            session.add(artifact)
        artifact.ocr_markdown = (
            "Selected text appears in markdown.\n"
            "This theorem statement is stored for retrieval."
        )
        artifact.ocr_blocks_json = {
            "pages": [[{"index": 3, "bbox_2d": [0, 0, 50, 10], "content": "Selected text"}]]
        }
        session.add(
            DocumentChunk(
                document_id=document.id,
                chunk_id="chunk-1",
                text="This theorem statement is stored for retrieval.",
                source_offsets={"start": 0, "end": 41},
                metadata_json={"page": 0},
                embedding=embed_query("This theorem statement is stored for retrieval."),
            )
        )
        await session.commit()


def test_extract_scope_reads_project_and_document_ids() -> None:
    scope = extract_scope(
        {
            "configurable": {
                "project_id": "9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
                "document_ids": ["e0a5a4a8-6f71-48c8-b91d-33ac8d004733"],
            }
        }
    )

    assert str(scope.project_id) == "9db6430f-139d-4c7d-a5ea-1659c16fe3d4"
    assert [str(document_id) for document_id in scope.document_ids] == [
        "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    ]


def test_create_chat_model_requires_llm_configuration() -> None:
    with pytest.raises(ValueError, match="model name"):
        create_chat_model(
            settings=Settings(
                llm_model=None,
                llm_api_key="key",
                llm_provider="openai",
                llm_base_url="http://litellm.local/v1",
            )
        )

    with pytest.raises(ValueError, match="API key"):
        create_chat_model(
            model="model",
            settings=Settings(
                llm_api_key=None,
                llm_provider="openai",
                llm_base_url="http://litellm.local/v1",
            ),
        )

    with pytest.raises(ValueError, match="base URL"):
        create_chat_model(
            settings=Settings(
                llm_model="model",
                llm_api_key="key",
                llm_provider="openai",
                llm_base_url=None,
            )
        )

    with pytest.raises(ValueError, match="provider"):
        create_chat_model(
            settings=Settings(
                llm_model="model",
                llm_api_key="key",
                llm_provider=None,
                llm_base_url="http://litellm.local/v1",
            )
        )


def test_create_chat_model_builds_openai_compatible_chat_model() -> None:
    model = create_chat_model(
        context={
            "agentModel": "zai-org/GLM-5.5",
            "agentApiKey": "key",
            "agentProvider": "openai",
            "agentBaseUrl": "http://litellm.local/v1",
        },
        settings=Settings(
            llm_model="zai-org/GLM-5.5",
            llm_api_key="key",
            llm_provider="openai",
            llm_base_url="http://litellm.local/v1",
        )
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model == "zai-org/GLM-5.5"
    assert model.api_key == "key"
    assert model.api_base == "http://litellm.local/v1"
    assert model.custom_llm_provider == "openai"
    assert model.request_timeout == 1200.0
    assert model.temperature is None
    assert model.max_retries == 3
    assert model.streaming is True
    assert model.extra_headers is None
    assert model.model_kwargs == {"drop_params": True}


def test_create_chat_model_uses_explicit_frontend_provider() -> None:
    model = create_chat_model(
        context={
            "agentModel": "moonshotai/kimi-k2",
            "agentApiKey": "key",
            "agentProvider": "moonshot",
            "agentBaseUrl": "https://api.moonshot.ai/v1",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        )
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model == "moonshotai/kimi-k2"
    assert model.api_base == "https://api.moonshot.ai/v1"
    assert model.custom_llm_provider == "moonshot"


def test_create_chat_model_does_not_mix_partial_frontend_route_with_env() -> None:
    with pytest.raises(ValueError, match="frontend agent settings"):
        create_chat_model(
            context={
                "agentModel": "frontend-model",
                "agentApiKey": "key",
                "agentBaseUrl": "https://api.example.test/v1",
            },
            settings=Settings(
                llm_model="fallback",
                llm_api_key="fallback",
                llm_provider="openai",
                llm_base_url="http://fallback.local/v1",
            ),
        )


def test_create_chat_model_rejects_auto_provider() -> None:
    with pytest.raises(ValueError, match="Provider must be explicit"):
        create_chat_model(
            context={
                "agentModel": "openrouter/google/gemma-4-26b-a4b-it:free",
                "agentApiKey": "key",
                "agentProvider": "auto",
                "agentBaseUrl": "https://openrouter.ai/api/v1",
            },
            settings=Settings(
                llm_model="fallback",
                llm_api_key="fallback",
                llm_provider="openai",
                llm_base_url="http://fallback.local/v1",
            ),
        )


def test_create_chat_model_supports_litellm_native_reasoning_settings() -> None:
    model = create_chat_model(
        context={
            "agentModel": "gpt-5-mini",
            "agentApiKey": "key",
            "agentProvider": "openai",
            "agentBaseUrl": "https://api.openai.com/v1",
            "agentReasoningEffort": "low",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        )
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {
        "reasoning_effort": "low",
        "drop_params": True,
    }


def test_create_chat_model_routes_explicit_openrouter_reasoning_settings() -> None:
    model = create_chat_model(
        context={
            "agentModel": "google/gemma-4-26b-a4b-it:free",
            "agentApiKey": "key",
            "agentProvider": "openrouter",
            "agentBaseUrl": "https://openrouter.ai/api/v1",
            "agentReasoningEffort": "high",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
        )
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.custom_llm_provider == "openrouter"
    assert model.model_kwargs == {"reasoning_effort": "high", "drop_params": True}


def test_create_chat_model_routes_prefixed_openrouter_model_with_base_url() -> None:
    model = create_chat_model(
        context={
            "agentModel": "openrouter/google/gemma-4-26b-a4b-it:free",
            "agentApiKey": "key",
            "agentProvider": "openrouter",
            "agentBaseUrl": "https://openrouter.ai/api/v1",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        )
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.custom_llm_provider == "openrouter"
    assert model.model == "openrouter/google/gemma-4-26b-a4b-it:free"
    assert model.api_base == "https://openrouter.ai/api/v1"


def test_create_chat_model_preserves_native_openrouter_model_ids() -> None:
    model = create_chat_model(
        context={
            "agentModel": "openrouter/elephant-alpha",
            "agentApiKey": "key",
            "agentProvider": "openrouter",
            "agentBaseUrl": "https://openrouter.ai/api/v1",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        )
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.custom_llm_provider == "openrouter"
    assert model.model == "openrouter/elephant-alpha"
    assert model.api_base == "https://openrouter.ai/api/v1"


def test_create_chat_model_omits_openrouter_reasoning_by_default() -> None:
    model = create_chat_model(
        context={
            "agentModel": "google/gemma-4-26b-a4b-it:free",
            "agentApiKey": "key",
            "agentProvider": "openrouter",
            "agentBaseUrl": "https://openrouter.ai/api/v1",
        },
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        )
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {"drop_params": True}


def test_create_chat_model_can_enable_explicit_thinking() -> None:
    model = create_chat_model(
        settings=Settings(
            llm_model="gpt-5-mini",
            llm_api_key="key",
            llm_provider="openai",
            llm_base_url="https://api.openai.com/v1",
            llm_reasoning_effort="high",
            llm_thinking_enabled=True,
        )
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {
        "reasoning_effort": "high",
        "thinking": {"type": "enabled"},
        "drop_params": True,
    }


def test_create_chat_model_merges_raw_litellm_model_kwargs() -> None:
    model = create_chat_model(
        settings=Settings(
            llm_model="openrouter/google/gemma-4-26b-a4b-it:free",
            llm_api_key="key",
            llm_provider="openrouter",
            llm_base_url="https://openrouter.ai/api/v1",
            llm_reasoning_effort="low",
            llm_model_kwargs_json='{"reasoning_effort": "high"}',
        )
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {
        "reasoning_effort": "high",
        "drop_params": True,
    }


def test_openrouter_drops_reasoning_effort_for_non_reasoning_models() -> None:
    optional_params = get_optional_params(
        model="google/gemma-4-26b-a4b-it:free",
        custom_llm_provider="openrouter",
        reasoning_effort="high",
        drop_params=True,
    )

    assert "reasoning_effort" not in optional_params


def test_create_chat_model_rejects_unknown_reasoning_values() -> None:
    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        create_chat_model(
            settings=Settings(
                llm_model="gpt-5-mini",
                llm_api_key="key",
                llm_provider="openai",
                llm_base_url="https://api.openai.com/v1",
                llm_reasoning_effort="extreme",
            )
        )


async def test_scope_helpers_validate_document_membership(client, session_factory, pdf_bytes: bytes) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "LangGraph"})).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()

    with pytest.raises(ValueError, match="Documents are not linked"):
        await list_scope_documents_impl(
            session_factory=session_factory,
            scope=extract_scope(
                {
                    "configurable": {
                        "project_id": project["id"],
                        "document_ids": ["e0a5a4a8-6f71-48c8-b91d-33ac8d004733"],
                    }
                }
            ),
        )

    await _seed_ready_document(session_factory, document["id"])
    no_selection = await resolve_active_selection_impl(
        session_factory=session_factory,
        scope=extract_scope(
            {"configurable": {"project_id": project["id"], "document_ids": [document["id"]]}}
        ),
        selection=None,
    )
    assert no_selection["selection_available"] is False


async def test_resolve_active_selection_prefers_raw_pdf_text(
    client,
    session_factory,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Raw Selection"})).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"])
    captured: dict[str, str] = {}
    document_id = document["id"]

    async def fake_resolve_with_alignment(self, *, document, pages, raw_text, session):
        del self, document, pages, session
        captured["raw_text"] = raw_text
        return {
            "document_id": UUID(document_id),
            "text": raw_text,
            "raw_pdf_text": raw_text,
            "sentence_indices": [],
            "source_offsets": {"start": None, "end": None},
            "matched_page_indices": [],
            "line_regions": [],
            "matched_blocks_by_page": [],
            "text_match_score": 0.0,
            "resolution_method": "raw_pdf_text",
        }

    monkeypatch.setattr(
        "app.langgraph.tools.SelectionResolutionService.resolve_with_alignment",
        fake_resolve_with_alignment,
    )

    result = await resolve_active_selection_impl(
        session_factory=session_factory,
        scope=extract_scope(
            {"configurable": {"project_id": project["id"], "document_ids": [document["id"]]}}
        ),
        selection={
            "document_id": document["id"],
            "pages": [{"page_index": 0, "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}]}],
            "text": "Thus, the synthetic question...",
            "raw_pdf_text": "display stable behavior on unseen trays. Thus, the synthetic question...",
        },
    )

    assert captured["raw_text"].startswith("display stable behavior")
    assert result["snippet"].startswith("display stable behavior")


async def test_graph_uses_retrieval_tool_for_one_turn(
    client, session_factory, pdf_bytes: bytes
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "PDF Chat Agent"})).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"])

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_scoped_context",
                        "args": {"query": "theorem statement", "limit": 3},
                        "id": "call-retrieve",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The theorem statement is stored in the retrieved chunk."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=MemorySaver(),
        session_factory_provider=lambda: session_factory,
    )
    config = {
        "configurable": {
            "thread_id": "thread-1",
        }
    }
    context = _pdf_chat_context(project_id=project["id"], document_ids=[document["id"]])

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Find the theorem statement")]},
        config=config,
        context=context,
    )

    assert isinstance(result["messages"][-1], AIMessage)
    assert "retrieved chunk" in result["messages"][-1].content.lower()
    assert any(isinstance(message, ToolMessage) for message in result["messages"])


async def test_graph_can_make_multiple_tool_calls_before_answering(
    client, session_factory, pdf_bytes: bytes
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "PDF Chat Agent"})).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"])

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_scoped_context",
                        "args": {"query": "theorem statement", "limit": 3},
                        "id": "call-retrieve",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_document_context",
                        "args": {
                            "document_id": document["id"],
                            "chunk_id": "chunk-1",
                            "max_chars": 1200,
                        },
                        "id": "call-document-context",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The theorem statement is confirmed by the detailed chunk context."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=MemorySaver(),
        session_factory_provider=lambda: session_factory,
    )
    context = _pdf_chat_context(project_id=project["id"], document_ids=[document["id"]])

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Find and confirm the theorem statement")]},
        config={"configurable": {"thread_id": "thread-multi-tool"}},
        context=context,
    )

    tool_messages = [message for message in result["messages"] if isinstance(message, ToolMessage)]
    assert len(tool_messages) >= 2
    assert isinstance(result["messages"][-1], AIMessage)
    assert "detailed chunk context" in result["messages"][-1].content.lower()


async def test_graph_uses_selection_tool_and_persists_messages(
    client, session_factory, pdf_bytes: bytes
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "PDF Chat Agent"})).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"])

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_scoped_context",
                        "args": {"query": "theorem statement", "limit": 3},
                        "id": "call-retrieve",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The theorem statement is stored in the retrieved chunk."),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "inspect_active_selection",
                        "args": {},
                        "id": "call-selection",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The selected snippet resolves to the OCR block containing Selected text."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=MemorySaver(),
        session_factory_provider=lambda: session_factory,
    )
    config = {
        "configurable": {
            "thread_id": "thread-1",
        }
    }
    context = _pdf_chat_context(project_id=project["id"], document_ids=[document["id"]])

    first = await agent.ainvoke(
        {"messages": [HumanMessage(content="Find the theorem statement")]},
        config=config,
        context=context,
    )
    assert "theorem statement" in first["messages"][-1].content.lower()

    selection: SelectionInput = {
        "document_id": document["id"],
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 0, "y0": 0, "x1": 50, "y1": 10}],
            }
        ],
        "text": "Selected text",
    }
    second = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use the selected snippet")]},
        config=config,
        context=_pdf_chat_context(
            project_id=project["id"],
            document_ids=[document["id"]],
            selection=selection,
        ),
    )

    assert "selected text" in second["messages"][-1].content.lower()
    all_messages = second["messages"]
    assert any(isinstance(message, ToolMessage) for message in all_messages)
    assert len(all_messages) >= 6


async def test_pdf_chat_agent_can_switch_models_per_turn_with_context(monkeypatch) -> None:
    first_model = ScriptedToolChatModel(responses=[AIMessage(content="Answered by first model.")])
    second_model = ScriptedToolChatModel(responses=[AIMessage(content="Answered by second model.")])

    def create_model_from_context(*, context, **kwargs):
        del kwargs
        return first_model if context["agentModel"] == "first" else second_model

    monkeypatch.setattr("app.langgraph.pdf_chat.create_chat_model", create_model_from_context)
    agent = create_pdf_chat_agent(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-model-switch"}}

    first = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use model one")]},
        config=config,
        context=_pdf_chat_context(
            project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            document_ids=[],
            agent_model="first",
        ),
    )
    second = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use model two")]},
        config=config,
        context=_pdf_chat_context(
            project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            document_ids=[],
            agent_model="second",
        ),
    )

    assert "first model" in first["messages"][-1].content
    assert "second model" in second["messages"][-1].content
    assert any(
        isinstance(message, AIMessage) and "first model" in message.content
        for message in second["messages"]
    )
