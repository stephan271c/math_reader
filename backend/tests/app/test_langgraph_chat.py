from __future__ import annotations

from uuid import UUID

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.langgraph.chat_model import create_chat_model
from app.langgraph.pdf_chat import (
    create_pdf_deep_agent,
    extract_selection,
)
from app.langgraph.tools import (
    list_scope_documents_impl,
    resolve_active_selection_impl,
)
from app.langgraph.pdf_chat import create_graph
from app.langgraph.scope import extract_scope
from app.models.document import Document, DocumentArtifact, DocumentChunk
from app.models.enums import DocumentStatus
from app.services.embedding import embed_query


class ScriptedToolChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs) -> Runnable:
        del tools, tool_choice, kwargs
        return self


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


def test_extract_selection_reads_optional_selection() -> None:
    selection = extract_selection(
        {
            "configurable": {
                "selection": {
                    "document_id": "doc-1",
                    "pages": [
                        {
                            "page_index": 1,
                            "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                        }
                    ],
                    "text": "hello",
                }
            }
        }
    )

    assert selection is not None
    assert selection["document_id"] == "doc-1"
    assert extract_selection({"configurable": {}}) is None


def test_create_chat_model_requires_llm_configuration() -> None:
    with pytest.raises(ValueError, match="model name"):
        create_chat_model(settings=Settings(llm_model=None, llm_api_key="key"))

    with pytest.raises(ValueError, match="API key"):
        create_chat_model(model="model", settings=Settings(llm_model="model", llm_api_key=None))


def test_create_chat_model_builds_openai_compatible_chat_model() -> None:
    model = create_chat_model(
        model="zai-org/GLM-5.5",
        config={
            "configurable": {
                "agentApiKey": "key",
                "agentBaseUrl": "http://litellm.local/v1",
            }
        },
        settings=Settings(
            llm_model="zai-org/GLM-5.5",
            llm_api_key="key",
            llm_base_url="http://litellm.local/v1",
        )
    )

    assert model.model_name == "zai-org/GLM-5.5"
    assert model.openai_api_base == "http://litellm.local/v1"
    assert model.temperature == 0.0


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


async def test_graph_uses_retrieval_tool_for_one_turn(
    client, session_factory, pdf_bytes: bytes
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Deep Agent"})).json()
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
    agent = create_pdf_deep_agent(model=fake_model, session_factory_provider=lambda: session_factory)
    graph = create_graph(checkpointer=MemorySaver(), agent=agent)
    config = {
        "configurable": {
            "thread_id": "thread-1",
            "project_id": project["id"],
            "document_ids": [document["id"]],
        }
    }

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Find the theorem statement")]},
        config=config,
    )

    assert isinstance(result["messages"][-1], AIMessage)
    assert "retrieved chunk" in result["messages"][-1].content.lower()
    assert any(isinstance(message, ToolMessage) for message in result["messages"])


async def test_graph_uses_selection_tool_and_persists_messages(
    client, session_factory, pdf_bytes: bytes
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Deep Agent"})).json()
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
    agent = create_pdf_deep_agent(model=fake_model, session_factory_provider=lambda: session_factory)
    graph = create_graph(checkpointer=MemorySaver(), agent=agent)
    config = {
        "configurable": {
            "thread_id": "thread-1",
            "project_id": project["id"],
            "document_ids": [document["id"]],
        }
    }

    first = await graph.ainvoke(
        {"messages": [HumanMessage(content="Find the theorem statement")]},
        config=config,
    )
    assert "theorem statement" in first["messages"][-1].content.lower()

    second = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Use the selected snippet")],
            "selection": {
                "document_id": document["id"],
                "pages": [
                    {
                        "page_index": 0,
                        "rects": [{"x0": 0, "y0": 0, "x1": 50, "y1": 10}],
                    }
                ],
                "text": "Selected text",
            },
        },
        config=config,
    )

    assert "selected text" in second["messages"][-1].content.lower()
    all_messages = second["messages"]
    assert any(isinstance(message, ToolMessage) for message in all_messages)
    assert len(all_messages) >= 6
