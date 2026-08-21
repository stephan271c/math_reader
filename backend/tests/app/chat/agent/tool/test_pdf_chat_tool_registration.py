from __future__ import annotations

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import tool

import app.chat.agent.pdf_chat as pdf_chat_module
from app.chat.assistant_payloads import PDF_CHAT_TOOL_INPUT_TYPES
from app.chat.agent.tool.registration import (
    build_pdf_chat_tools,
    canonicalize_pdf_chat_tool_input,
)
from app.chat.context.read_file_limits import MAX_READ_FILE_LIMIT
from app.core.config import get_settings
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


def _pdf_chat_tools(session_factory):
    return build_pdf_chat_tools(
        session_factory=session_factory,
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
    )


def test_registered_tool_names_includes_base_tool_middleware_tools() -> None:
    @tool
    def regular_tool() -> str:
        """Return a regular tool result."""
        return "ok"

    @tool
    def middleware_tool() -> str:
        """Return a middleware tool result."""
        return "ok"

    class BaseToolMiddleware(AgentMiddleware):
        tools = [middleware_tool]

    names = pdf_chat_module._registered_tool_names(
        tools=[regular_tool],
        middleware=[BaseToolMiddleware()],
    )

    assert names == {"regular_tool", "middleware_tool"}


def test_registered_tool_names_rejects_dict_app_tools() -> None:
    with pytest.raises(TypeError, match="PDF chat tools must be BaseTool instances"):
        pdf_chat_module._registered_tool_names(
            tools=[{"name": "flat_dict_tool"}],
            middleware=[],
        )


def test_registered_tool_names_rejects_dict_middleware_tools() -> None:
    class DictToolMiddleware(AgentMiddleware):
        tools = [{"name": "flat_dict_tool"}]

    with pytest.raises(
        TypeError,
        match="PDF chat middleware tools must be BaseTool instances",
    ):
        pdf_chat_module._registered_tool_names(
            tools=[],
            middleware=[DictToolMiddleware()],
        )


def test_pdf_chat_tools_match_the_canonical_tool_set(session_factory) -> None:
    registered_tools = _pdf_chat_tools(session_factory)
    tool_names = {item.name for item in registered_tools}

    assert tool_names == set(PDF_CHAT_TOOL_INPUT_TYPES)
    for registered_tool in registered_tools:
        canonical_input_type = PDF_CHAT_TOOL_INPUT_TYPES[registered_tool.name]
        args_schema = registered_tool.args_schema
        assert isinstance(args_schema, type)
        assert issubclass(args_schema, canonical_input_type)


def test_external_source_tool_inputs_are_strict_and_bounded() -> None:
    admitted = canonicalize_pdf_chat_tool_input(
        tool_name="external_source_search",
        tool_input={
            "query": "descent",
            "sources": ["stacks", "nlab"],
            "limit_per_source": 5,
        },
    )
    assert admitted.sources == ("stacks", "nlab")

    wikipedia = canonicalize_pdf_chat_tool_input(
        tool_name="external_source_search",
        tool_input={"query": "Fixture Author", "sources": ["wikipedia"]},
    )
    assert wikipedia.sources == ("wikipedia",)

    defaults = canonicalize_pdf_chat_tool_input(
        tool_name="external_source_search",
        tool_input={"query": "groups"},
    )
    assert defaults.sources == ()
    with pytest.raises(ValueError):
        canonicalize_pdf_chat_tool_input(
            tool_name="external_source_search",
            tool_input={"query": "descent", "limit_per_source": 6},
        )


def test_external_source_fetch_matches_document_read_style_contract(
    session_factory,
) -> None:
    fetch_tool = next(
        item
        for item in _pdf_chat_tools(session_factory)
        if item.name == "external_source_fetch"
    )

    assert set(fetch_tool.args) == {"source", "article", "offset", "limit"}
    admitted = canonicalize_pdf_chat_tool_input(
        tool_name="external_source_fetch",
        tool_input={
            "source": "nlab",
            "article": "Sheaf",
            "offset": 120,
        },
    )
    assert admitted.offset == 120
    assert admitted.limit == 200
    with pytest.raises(ValueError):
        canonicalize_pdf_chat_tool_input(
            tool_name="external_source_fetch",
            tool_input={"article_id": "nlab:legacy-handle"},
        )


def test_arxiv_tool_inputs_require_versioned_ids_and_bounded_windows() -> None:
    admitted = canonicalize_pdf_chat_tool_input(
        tool_name="arxiv_search",
        tool_input={
            "query": "derived categories",
            "authors": ["Fixture Author"],
            "categories": ["math.AG"],
            "submitted_from": "2024-01-01",
            "submitted_until": "2024-12-31",
            "limit": 4,
        },
    )
    assert admitted.authors == ("Noether",)
    assert admitted.categories == ("math.AG",)

    canonicalize_pdf_chat_tool_input(
        tool_name="arxiv_read",
        tool_input={"versioned_arxiv_id": "2012.40076v2", "max_chars": 8_000},
    )
    with pytest.raises(ValueError):
        canonicalize_pdf_chat_tool_input(
            tool_name="arxiv_read",
            tool_input={"versioned_arxiv_id": "2012.40076"},
        )
    with pytest.raises(ValueError):
        canonicalize_pdf_chat_tool_input(
            tool_name="arxiv_read",
            tool_input={
                "versioned_arxiv_id": "2012.40076v2",
                "section_id": "section-1",
                "cursor": "cursor",
            },
        )
    with pytest.raises(ValueError):
        canonicalize_pdf_chat_tool_input(
            tool_name="external_source_fetch",
            tool_input={
                "source": "stacks",
                "article": "descent.tex",
                "limit": 2_001,
            },
        )


def test_statement_search_tool_accepts_optional_document_id_only(
    session_factory,
) -> None:
    search_tool = next(
        item
        for item in _pdf_chat_tools(session_factory)
        if item.name == "statement_search"
    )
    document_id_field = search_tool.args_schema.model_fields["document_id"]

    assert "scope" not in search_tool.args
    assert "document_id" in search_tool.args
    assert document_id_field.is_required() is False
    assert document_id_field.default is None
    assert "limit" not in search_tool.args


def test_retrieve_project_context_tool_accepts_optional_scope_and_document_id(
    session_factory,
) -> None:
    retrieve_tool = next(
        item
        for item in _pdf_chat_tools(session_factory)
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


def test_retrieve_project_context_tool_rejects_limit_above_twenty() -> None:
    assert (
        canonicalize_pdf_chat_tool_input(
            tool_name="retrieve_project_context",
            tool_input={"query": "bounded", "limit": 20},
        ).limit
        == 20
    )

    with pytest.raises(ValueError, match="less than or equal to 20"):
        canonicalize_pdf_chat_tool_input(
            tool_name="retrieve_project_context",
            tool_input={"query": "unbounded", "limit": 21},
        )


def test_read_file_tool_rejects_limit_above_public_maximum() -> None:
    assert (
        canonicalize_pdf_chat_tool_input(
            tool_name="read_file",
            tool_input={"limit": MAX_READ_FILE_LIMIT},
        ).limit
        == MAX_READ_FILE_LIMIT
    )

    with pytest.raises(
        ValueError, match=f"less than or equal to {MAX_READ_FILE_LIMIT}"
    ):
        canonicalize_pdf_chat_tool_input(
            tool_name="read_file",
            tool_input={"limit": MAX_READ_FILE_LIMIT + 1},
        )


def test_retrieve_project_context_tool_guides_query_rewriting(session_factory) -> None:
    retrieve_tool = next(
        item
        for item in _pdf_chat_tools(session_factory)
        if item.name == "retrieve_project_context"
    )
    description = " ".join(retrieve_tool.description.lower().split())

    assert "preserve the user's intent" in description
    assert "concrete entities" in description
    assert "concise and retrieval-focused" in description
    assert "do not include" in description
    assert "markdown, prose, or explanations" in description
