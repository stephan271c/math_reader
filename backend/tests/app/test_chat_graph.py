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
from app.chat.graph.chat_model import create_chat_model
from app.chat.graph.pdf_chat import build_pdf_chat_system_prompt, create_pdf_chat_agent
from app.chat.graph.tools import (
    MAX_READ_FILE_LINE_CHARS,
    MAX_READ_FILE_TOTAL_CHARS,
    _resolve_read_file_document_id,
    _resolve_retrieval_document_id,
    build_pdf_chat_tools,
    list_project_documents_impl,
    read_file_impl,
    retrieve_project_context_impl,
)
from app.chat.graph.scope import extract_scope
from app.chat.graph.types import PdfChatContext, SelectionInput
from app.documents.models import Document, DocumentArtifact
from app.rag.models import DocumentChunk
from app.documents.enums import DocumentStatus
from app.rag.embeddings import embed_query


class ScriptedToolChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs) -> Runnable:
        del tools, tool_choice, kwargs
        return self


def _pdf_chat_context(
    *,
    project_id: str,
    selection: SelectionInput | None = None,
    agent_model: str | None = None,
    agent_api_key: str | None = None,
    agent_provider: str | None = None,
    agent_base_url: str | None = None,
    current_pdf_name: str | None = None,
    current_pdf_document_id: str | None = None,
) -> PdfChatContext:
    return {
        "project_id": project_id,
        "selection": selection,
        "currentPdfName": current_pdf_name,
        "currentPdfDocumentId": current_pdf_document_id,
        "agentModel": agent_model,
        "agentApiKey": agent_api_key,
        "agentProvider": agent_provider,
        "agentBaseUrl": agent_base_url,
    }


async def _seed_ready_document(
    session_factory,
    document_id: str,
    markdown: str | None = None,
) -> None:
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
        artifact.ocr_markdown = markdown or (
            "Selected text appears in markdown.\n"
            "This theorem statement is stored for retrieval."
        )
        artifact.ocr_blocks_json = {
            "pages": [
                [{"index": 3, "bbox_2d": [0, 0, 50, 10], "content": "Selected text"}]
            ]
        }
        session.add(
            DocumentChunk(
                document_id=document.id,
                chunk_id="chunk-1",
                text="This theorem statement is stored for retrieval.",
                source_offsets={"start": 0, "end": 41},
                metadata_json={"page": 0},
                embedding=embed_query(
                    "This theorem statement is stored for retrieval."
                ),
            )
        )
        await session.commit()


def test_extract_scope_reads_project_id() -> None:
    scope = extract_scope(
        {
            "configurable": {
                "project_id": "9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            }
        }
    )

    assert str(scope.project_id) == "9db6430f-139d-4c7d-a5ea-1659c16fe3d4"


def test_pdf_chat_prompt_includes_current_pdf_name_and_selection() -> None:
    prompt = build_pdf_chat_system_prompt(
        _pdf_chat_context(
            project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            current_pdf_name="Active Paper.pdf",
            selection={
                "document_id": "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
                "pages": [
                    {"page_index": 0, "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}]}
                ],
                "text": "Selected theorem text",
            },
        )
    )

    assert "Current open PDF: Active Paper.pdf" in prompt
    assert "Active PDF selection:" in prompt
    assert "Pages: 1" in prompt
    assert "Selected theorem text" in prompt
    assert "scope='current_pdf'" in prompt
    assert "inspect_active_selection" not in prompt


def test_pdf_chat_prompt_handles_absent_turn_context() -> None:
    prompt = build_pdf_chat_system_prompt(None)

    assert "Current open PDF: none" in prompt
    assert "Active PDF selection: none" in prompt


def test_pdf_chat_tools_do_not_include_selection_inspection_tool() -> None:
    tool_names = {item.name for item in build_pdf_chat_tools()}

    assert "inspect_active_selection" not in tool_names
    assert tool_names == {
        "list_project_documents",
        "retrieve_project_context",
        "read_file",
    }


def test_retrieve_project_context_tool_accepts_optional_scope_and_document_id() -> None:
    retrieve_tool = next(
        item
        for item in build_pdf_chat_tools()
        if item.name == "retrieve_project_context"
    )
    scope_field = retrieve_tool.args_schema.model_fields["scope"]
    document_id_field = retrieve_tool.args_schema.model_fields["document_id"]

    assert "scope" in retrieve_tool.args
    assert scope_field.is_required() is False
    assert scope_field.default is None
    assert "document_id" in retrieve_tool.args
    assert document_id_field.is_required() is False
    assert document_id_field.default is None


def test_resolve_retrieval_document_id_handles_project_and_document_scope() -> None:
    context = _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
    )

    assert _resolve_retrieval_document_id(context, None, None) is None
    assert (
        _resolve_retrieval_document_id(
            context, None, " e0a5a4a8-6f71-48c8-b91d-33ac8d004733 "
        )
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )
    assert _resolve_retrieval_document_id(context, "project", None) is None
    assert (
        _resolve_retrieval_document_id(
            context, "document", "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
        )
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )


def test_resolve_retrieval_document_id_handles_current_pdf_scope() -> None:
    context = _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
        current_pdf_document_id=" e0a5a4a8-6f71-48c8-b91d-33ac8d004733 ",
    )

    assert (
        _resolve_retrieval_document_id(context, "current_pdf", None)
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )


@pytest.mark.parametrize(
    ("scope", "document_id", "message"),
    [
        ("current_pdf", None, "No current PDF is open"),
        ("document", None, "requires document_id"),
        (
            "project",
            "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
            "cannot include document_id",
        ),
        (
            "current_pdf",
            "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
            "cannot include document_id",
        ),
    ],
)
def test_resolve_retrieval_document_id_rejects_invalid_scope_combinations(
    scope: str,
    document_id: str | None,
    message: str,
) -> None:
    context = _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
    )

    with pytest.raises(ValueError, match=message):
        _resolve_retrieval_document_id(context, scope, document_id)  # type: ignore[arg-type]


def test_read_file_requires_document_id_without_current_pdf() -> None:
    with pytest.raises(ValueError, match="Provide document_id explicitly"):
        _resolve_read_file_document_id(
            _pdf_chat_context(
                project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            ),
            None,
        )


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
        ),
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
        ),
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
        ),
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
        ),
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
        ),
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
        ),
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
        ),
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


async def test_list_project_documents_returns_project_documents(
    client, session_factory, pdf_bytes: bytes
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "LangGraph"})).json()
    first_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("first.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    second_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("second.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()

    documents = await list_project_documents_impl(
        session_factory=session_factory,
        scope=extract_scope(
            {
                "configurable": {
                    "project_id": project["id"],
                }
            }
        ),
    )

    assert {document.id for document in documents} == {
        first_document["id"],
        second_document["id"],
    }


async def test_retrieve_project_context_defaults_to_project_and_can_filter_document(
    client,
    session_factory,
    pdf_bytes: bytes,
    monkeypatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Project Retrieval"})
    ).json()
    first_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("first.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    second_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("second.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    other_project = (
        await client.post("/api/v1/projects", json={"name": "Other Project"})
    ).json()
    other_document = (
        await client.post(
            f"/api/v1/projects/{other_project['id']}/documents/upload",
            files={"file": ("other.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    async with session_factory() as session:
        session.add_all(
            [
                DocumentChunk(
                    document_id=UUID(first_document["id"]),
                    chunk_id="first-chunk",
                    text="First document context.",
                    embedding=[0.5, 0.0],
                ),
                DocumentChunk(
                    document_id=UUID(second_document["id"]),
                    chunk_id="second-chunk",
                    text="Second document context.",
                    embedding=[2.0, 0.0],
                ),
            ]
        )
        await session.commit()

    scope = extract_scope(
        {
            "configurable": {
                "project_id": project["id"],
            }
        }
    )

    project_results = await retrieve_project_context_impl(
        session_factory=session_factory,
        scope=scope,
        query="context",
        limit=2,
    )
    document_results = await retrieve_project_context_impl(
        session_factory=session_factory,
        scope=scope,
        query="context",
        document_id=second_document["id"],
        limit=2,
    )

    assert [item["chunk_id"] for item in project_results] == [
        "second-chunk",
        "first-chunk",
    ]
    assert [item["chunk_id"] for item in document_results] == ["second-chunk"]

    with pytest.raises(ValueError, match="not linked"):
        await retrieve_project_context_impl(
            session_factory=session_factory,
            scope=scope,
            query="context",
            document_id=other_document["id"],
            limit=2,
        )


async def test_read_file_reads_default_window(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Read"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    markdown = "\n".join(f"Line {index}" for index in range(1, 602))
    await _seed_ready_document(session_factory, document["id"], markdown=markdown)

    result = await read_file_impl(
        session_factory=session_factory,
        scope=extract_scope(
            {
                "configurable": {
                    "project_id": project["id"],
                }
            }
        ),
        document_id=document["id"],
    )

    assert result["content_type"] == "ocr_markdown"
    assert result["line_numbering"] == "1-indexed"
    assert result["offset"] == 1
    assert result["limit"] == 200
    assert result["total_lines"] == 601
    assert result["start_line"] == 1
    assert result["end_line"] == 200
    assert result["has_more"] is True
    assert result["next_offset"] == 201
    assert result["truncated_by"] == "line_limit"
    assert result["text"].splitlines()[0] == "00001 | Line 1"
    assert result["text"].splitlines()[-1] == "00200 | Line 200"


async def test_read_file_allows_project_document(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Project Markdown Read"})
    ).json()
    await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("first.pdf", pdf_bytes, "application/pdf")},
    )
    second_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("second.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        second_document["id"],
        markdown="Second document markdown.",
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=extract_scope(
            {
                "configurable": {
                    "project_id": project["id"],
                }
            }
        ),
        document_id=second_document["id"],
    )

    assert result["document_id"] == second_document["id"]
    assert result["text"] == "00001 | Second document markdown."


async def test_read_file_honors_source_line_limit_and_splits_long_lines(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Slice"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        document["id"],
        markdown="\n".join(
            ["Alpha", "Beta", "x" * (MAX_READ_FILE_LINE_CHARS + 1), "Delta"]
        ),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=extract_scope(
            {
                "configurable": {
                    "project_id": project["id"],
                }
            }
        ),
        document_id=document["id"],
        offset=3,
        limit=1,
    )

    lines = result["text"].splitlines()
    assert result["start_line"] == 3
    assert result["end_line"] == 3
    assert result["has_more"] is True
    assert result["next_offset"] == 4
    assert result["truncated_by"] == "line_limit"
    assert lines[0].startswith("00003 | ")
    assert len(lines[0].removeprefix("00003 | ")) == MAX_READ_FILE_LINE_CHARS
    assert lines[1] == "00003.1 | x"


async def test_read_file_reports_line_limit_truncation(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Line Limit"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        document["id"],
        markdown="\n".join(["Alpha", "Beta", "Gamma"]),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=extract_scope(
            {
                "configurable": {
                    "project_id": project["id"],
                }
            }
        ),
        document_id=document["id"],
        limit=2,
    )

    assert result["end_line"] == 2
    assert result["has_more"] is True
    assert result["next_offset"] == 3
    assert result["truncated_by"] == "line_limit"
    assert result["text"].splitlines() == ["00001 | Alpha", "00002 | Beta"]


async def test_read_file_reports_total_char_truncation(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Char Limit"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        document["id"],
        markdown="\n".join("x" * 2000 for _ in range(30)),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=extract_scope(
            {
                "configurable": {
                    "project_id": project["id"],
                }
            }
        ),
        document_id=document["id"],
        limit=30,
    )

    text = result["text"]
    assert len(text) <= MAX_READ_FILE_TOTAL_CHARS
    assert result["end_line"] == 24
    assert result["has_more"] is True
    assert result["next_offset"] == 25
    assert result["truncated_by"] == "total_chars"
    assert len(text.splitlines()) == 24


async def test_read_file_truncates_single_line_that_exceeds_total_char_limit(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Huge Markdown Line"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        document["id"],
        markdown="\n".join(["x" * (MAX_READ_FILE_TOTAL_CHARS + 1000), "Beta"]),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=extract_scope(
            {
                "configurable": {
                    "project_id": project["id"],
                }
            }
        ),
        document_id=document["id"],
        limit=2,
    )

    text = result["text"]
    assert len(text) <= MAX_READ_FILE_TOTAL_CHARS
    assert result["start_line"] == 1
    assert result["end_line"] == 1
    assert result["has_more"] is True
    assert result["next_offset"] == 2
    assert result["truncated_by"] == "total_chars"
    assert text.startswith("00001 | ")
    assert text.endswith("[line truncated to fit read_file total char limit]")


async def test_read_file_clamps_limit(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Clamp"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    markdown = "\n".join(f"Line {index}" for index in range(1, 2102))
    await _seed_ready_document(session_factory, document["id"], markdown=markdown)

    result = await read_file_impl(
        session_factory=session_factory,
        scope=extract_scope(
            {
                "configurable": {
                    "project_id": project["id"],
                }
            }
        ),
        document_id=document["id"],
        limit=9999,
    )

    assert result["limit"] == 2000
    assert result["end_line"] == 2000
    assert result["has_more"] is True
    assert result["next_offset"] == 2001
    assert result["truncated_by"] == "line_limit"


async def test_read_file_rejects_unlinked_document(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    first_project = (
        await client.post("/api/v1/projects", json={"name": "First"})
    ).json()
    second_project = (
        await client.post("/api/v1/projects", json={"name": "Second"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{first_project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"])

    with pytest.raises(ValueError, match="not linked to the configured project"):
        await read_file_impl(
            session_factory=session_factory,
            scope=extract_scope(
                {
                    "configurable": {
                        "project_id": second_project["id"],
                    }
                }
            ),
            document_id=document["id"],
        )


async def test_read_file_rejects_document_without_ocr(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "No OCR"})).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()

    with pytest.raises(ValueError, match="OCR markdown"):
        await read_file_impl(
            session_factory=session_factory,
            scope=extract_scope(
                {
                    "configurable": {
                        "project_id": project["id"],
                    }
                }
            ),
            document_id=document["id"],
        )


async def test_read_file_rejects_offset_beyond_document(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Offset Beyond"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"], markdown="Alpha\nBeta")

    with pytest.raises(ValueError, match="2 lines total"):
        await read_file_impl(
            session_factory=session_factory,
            scope=extract_scope(
                {
                    "configurable": {
                        "project_id": project["id"],
                    }
                }
            ),
            document_id=document["id"],
            offset=3,
        )


async def test_graph_uses_retrieval_tool_for_one_turn(
    client, session_factory, pdf_bytes: bytes
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "PDF Chat Agent"})
    ).json()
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
                        "name": "retrieve_project_context",
                        "args": {"query": "theorem statement", "limit": 3},
                        "id": "call-retrieve",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="The theorem statement is stored in the retrieved chunk."
            ),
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
    context = _pdf_chat_context(project_id=project["id"])

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Find the theorem statement")]},
        config=config,
        context=context,
    )

    assert isinstance(result["messages"][-1], AIMessage)
    assert "retrieved chunk" in result["messages"][-1].content.lower()
    assert any(isinstance(message, ToolMessage) for message in result["messages"])


async def test_graph_retrieval_scope_current_pdf_uses_runtime_context(
    client,
    session_factory,
    pdf_bytes: bytes,
    monkeypatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "PDF Chat Current RAG"})
    ).json()
    current_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("current.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    other_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("other.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    async with session_factory() as session:
        session.add_all(
            [
                DocumentChunk(
                    document_id=UUID(current_document["id"]),
                    chunk_id="current-chunk",
                    text="Current PDF retrieval context.",
                    embedding=[0.5, 0.0],
                ),
                DocumentChunk(
                    document_id=UUID(other_document["id"]),
                    chunk_id="other-chunk",
                    text="Other PDF retrieval context.",
                    embedding=[2.0, 0.0],
                ),
            ]
        )
        await session.commit()

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_project_context",
                        "args": {
                            "query": "retrieval context",
                            "scope": "current_pdf",
                            "limit": 2,
                        },
                        "id": "call-retrieve-current",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The current PDF context was retrieved."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=MemorySaver(),
        session_factory_provider=lambda: session_factory,
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Search the open PDF")]},
        config={"configurable": {"thread_id": "thread-current-retrieval"}},
        context=_pdf_chat_context(
            project_id=project["id"],
            current_pdf_document_id=current_document["id"],
        ),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert tool_messages
    assert "Current PDF retrieval context." in tool_messages[-1].content
    assert "Other PDF retrieval context." not in tool_messages[-1].content


async def test_graph_can_read_file_before_answering(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "PDF Chat Agent"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(
        session_factory, document["id"], markdown="Alpha\nBeta\nGamma"
    )

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {
                            "document_id": document["id"],
                            "offset": 2,
                            "limit": 1,
                        },
                        "id": "call-read-markdown",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The requested markdown line says Beta."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=MemorySaver(),
        session_factory_provider=lambda: session_factory,
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Read line 2")]},
        config={"configurable": {"thread_id": "thread-read-markdown"}},
        context=_pdf_chat_context(project_id=project["id"]),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert tool_messages
    assert "00002 | Beta" in tool_messages[-1].content
    assert "beta" in result["messages"][-1].content.lower()


async def test_graph_read_file_defaults_to_current_pdf_document(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "PDF Chat Current"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"], markdown="Alpha\nBeta")

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"offset": 2, "limit": 1},
                        "id": "call-read-current",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The current PDF line says Beta."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=MemorySaver(),
        session_factory_provider=lambda: session_factory,
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Read line 2 of the open PDF")]},
        config={"configurable": {"thread_id": "thread-read-current"}},
        context=_pdf_chat_context(
            project_id=project["id"],
            current_pdf_document_id=document["id"],
        ),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert tool_messages
    assert "00002 | Beta" in tool_messages[-1].content


async def test_graph_can_make_multiple_tool_calls_before_answering(
    client, session_factory, pdf_bytes: bytes
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "PDF Chat Agent"})
    ).json()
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
                        "name": "retrieve_project_context",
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
                        "name": "read_file",
                        "args": {
                            "document_id": document["id"],
                            "offset": 1,
                            "limit": 2,
                        },
                        "id": "call-read-file",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="The theorem statement is confirmed by retrieval and OCR lines."
            ),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=MemorySaver(),
        session_factory_provider=lambda: session_factory,
    )
    context = _pdf_chat_context(project_id=project["id"])

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Find and confirm the theorem statement")]},
        config={"configurable": {"thread_id": "thread-multi-tool"}},
        context=context,
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert len(tool_messages) >= 2
    assert (
        "00002 | This theorem statement is stored for retrieval."
        in tool_messages[-1].content
    )
    assert isinstance(result["messages"][-1], AIMessage)
    assert "ocr lines" in result["messages"][-1].content.lower()


async def test_graph_uses_selection_prompt_context_and_persists_messages(
    client, session_factory, pdf_bytes: bytes
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "PDF Chat Agent"})
    ).json()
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
                        "name": "retrieve_project_context",
                        "args": {"query": "theorem statement", "limit": 3},
                        "id": "call-retrieve",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="The theorem statement is stored in the retrieved chunk."
            ),
            AIMessage(
                content="The selected snippet resolves to the OCR block containing Selected text."
            ),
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
    context = _pdf_chat_context(project_id=project["id"])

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
            selection=selection,
        ),
    )

    assert "selected text" in second["messages"][-1].content.lower()
    all_messages = second["messages"]
    assert any(isinstance(message, ToolMessage) for message in all_messages)
    assert len(all_messages) >= 6


async def test_pdf_chat_agent_can_switch_models_per_turn_with_context(
    monkeypatch,
) -> None:
    first_model = ScriptedToolChatModel(
        responses=[AIMessage(content="Answered by first model.")]
    )
    second_model = ScriptedToolChatModel(
        responses=[AIMessage(content="Answered by second model.")]
    )

    def create_model_from_context(*, context, **kwargs):
        del kwargs
        return first_model if context["agentModel"] == "first" else second_model

    monkeypatch.setattr(
        "app.chat.graph.pdf_chat.create_chat_model", create_model_from_context
    )
    agent = create_pdf_chat_agent(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "thread-model-switch"}}

    first = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use model one")]},
        config=config,
        context=_pdf_chat_context(
            project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            agent_model="first",
        ),
    )
    second = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use model two")]},
        config=config,
        context=_pdf_chat_context(
            project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            agent_model="second",
        ),
    )

    assert "first model" in first["messages"][-1].content
    assert "second model" in second["messages"][-1].content
    assert any(
        isinstance(message, AIMessage) and "first model" in message.content
        for message in second["messages"]
    )
