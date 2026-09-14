from __future__ import annotations

from uuid import uuid4

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import ToolRuntime, tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

import app.chat.agent.pdf_chat as pdf_chat_module
from app.chat.agent.external_source_authorization import (
    ExternalSourceAuthorizationSnapshot,
    _authorized_model_tools,
)
from app.chat.assistant_payloads import PDF_CHAT_TOOL_INPUT_TYPES
from app.chat.agent.project_files.source_reader import read_external_file
from app.chat.agent.tool.registration import (
    build_pdf_chat_tools,
    canonicalize_pdf_chat_tool_input,
)
from app.chat.agent.tool.errors import ModelToolInputError, ModelToolUnavailableError
from app.core.config import get_settings
from app.external_sources.errors import (
    ExternalSourceNotFoundError,
    ExternalSourceUnavailableError,
)
from app.external_sources.models import ExternalSourcePreferenceSource
from tests.app.chat_agent_helpers import _pdf_chat_model_call_context
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


def _pdf_chat_tools(session_factory):
    return build_pdf_chat_tools(
        session_factory=session_factory,
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
    )


def _external_source_tool_call(
    name: str, *, project_id=None, **arguments: object
) -> dict[str, object]:
    runtime = ToolRuntime(
        state={},
        context=_pdf_chat_model_call_context(project_id=str(project_id or uuid4())),
        config={},
        stream_writer=lambda _: None,
        tool_call_id=f"call-{name}",
        store=None,
    )
    return {
        "name": name,
        "args": {**arguments, "runtime": runtime},
        "id": f"call-{name}",
        "type": "tool_call",
    }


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


def test_custom_base_tool_keeps_its_declared_closed_schema() -> None:
    @tool
    def middleware_tool(value: str, count: int = 1) -> str:
        """Return one custom middleware result."""
        return value * count

    projected = _authorized_model_tools(
        [middleware_tool],
        ExternalSourceAuthorizationSnapshot(enabled_sources=frozenset()),
    )

    assert convert_to_openai_tool(projected[0])["function"]["parameters"] == {
        "additionalProperties": False,
        "properties": {
            "value": {"type": "string"},
            "count": {"default": 1, "type": "integer"},
        },
        "required": ["value"],
        "type": "object",
    }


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

    assert tool_names == {
        "search_project",
        "search_statements",
        "search_external_sources",
        "search_arxiv",
    }
    for registered_tool in registered_tools:
        canonical_input_type = PDF_CHAT_TOOL_INPUT_TYPES[registered_tool.name]
        args_schema = registered_tool.args_schema
        assert isinstance(args_schema, type)
        assert issubclass(args_schema, canonical_input_type)


def test_authorized_provider_tool_schemas_match_exact_closed_contracts() -> None:
    tools = _authorized_model_tools(
        build_pdf_chat_tools(
            session_factory=object(),  # type: ignore[arg-type]
            settings=get_settings(),
            embedding_runtime=StubEmbeddingRuntime(),
        ),
        ExternalSourceAuthorizationSnapshot(
            enabled_sources=frozenset(ExternalSourcePreferenceSource)
        ),
    )
    schemas = {
        tool.name: convert_to_openai_tool(tool)["function"]["parameters"]
        for tool in tools
    }

    # Field prose is independently asserted at the final model binding.
    for schema in schemas.values():
        for field in schema["properties"].values():
            assert field.pop("description")

    nullable_string = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    nullable_date = {
        "anyOf": [
            {"format": "date", "type": "string"},
            {"type": "null"},
        ],
        "default": None,
    }
    assert schemas == {
        "search_project": {
            "additionalProperties": False,
            "properties": {
                "document_id": nullable_string | {"default": None},
                "query": {"type": "string"},
                "scope": {
                    "enum": ["project", "document"],
                    "type": "string",
                },
            },
            "required": ["query", "scope"],
            "type": "object",
        },
        "search_statements": {
            "additionalProperties": False,
            "properties": {
                "document_id": {"type": "string"},
                "query": {"type": "string"},
            },
            "required": ["query", "document_id"],
            "type": "object",
        },
        "search_external_sources": {
            "additionalProperties": False,
            "properties": {
                "query": {"minLength": 1, "type": "string"},
                "sources": {
                    "default": [],
                    "items": {
                        "enum": ["nlab", "stacks", "wikipedia"],
                        "type": "string",
                    },
                    "maxItems": 3,
                    "type": "array",
                    "uniqueItems": True,
                },
            },
            "required": ["query"],
            "type": "object",
        },
        "search_arxiv": {
            "additionalProperties": False,
            "properties": {
                "authors": {
                    "default": [],
                    "items": {
                        "maxLength": 160,
                        "minLength": 1,
                        "type": "string",
                    },
                    "maxItems": 8,
                    "type": "array",
                },
                "categories": {
                    "default": [],
                    "items": {
                        "maxLength": 32,
                        "minLength": 1,
                        "type": "string",
                    },
                    "maxItems": 8,
                    "type": "array",
                },
                "query": {"maxLength": 512, "minLength": 1, "type": "string"},
                "submitted_from": nullable_date,
                "submitted_until": nullable_date,
            },
            "required": ["query"],
            "type": "object",
        },
    }


def test_tool_descriptions_exclude_deleted_contract_vocabulary() -> None:
    tools = _authorized_model_tools(
        build_pdf_chat_tools(
            session_factory=object(),  # type: ignore[arg-type]
            settings=get_settings(),
            embedding_runtime=StubEmbeddingRuntime(),
        ),
        ExternalSourceAuthorizationSnapshot(
            enabled_sources=frozenset(ExternalSourcePreferenceSource)
        ),
    )
    descriptions = "\n".join(tool.description for tool in tools)

    for deleted_name in (
        "read_source",
        "list_project_documents",
        "arxiv_read",
        "external_source_fetch",
        "read_ref",
        "next_read_ref",
        "current_pdf",
        "limit_per_source",
        "section_id",
        "cursor",
        "next_cursor",
        "max_chars",
        "renderer",
        "document_ref",
        "citation_id",
        "chunk_id",
        "score",
        "markdown_location",
        "name_resolution",
        "equations",
        "companions",
        "line_numbering",
        "total_lines",
        "has_more",
        "truncated_by",
        "content_type",
        "canonical_url",
        "retryable",
        "error_code",
    ):
        assert deleted_name not in descriptions
    assert "[source:" not in descriptions


@pytest.mark.parametrize(
    ("tool_name", "valid_input"),
    [
        ("ls", {"path": "/documents/"}),
        ("search_project", {"query": "q", "scope": "project"}),
        (
            "search_statements",
            {"query": "Theorem 1", "document_id": "doc-1"},
        ),
        ("read_file", {"file_path": "/documents/paper.md"}),
        ("write_file", {"file_path": "/notes/notes.md", "content": "Saved note"}),
        (
            "edit_file",
            {
                "file_path": "/notes/notes.md",
                "old_string": "Saved",
                "new_string": "Revised",
            },
        ),
        ("search_external_sources", {"query": "q"}),
        ("search_arxiv", {"query": "q"}),
    ],
)
def test_every_canonical_tool_input_rejects_unknown_properties(
    tool_name: str,
    valid_input: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="unexpected fields: unexpected"):
        canonicalize_pdf_chat_tool_input(
            tool_name=tool_name,
            tool_input=valid_input | {"unexpected": True},
        )


def test_external_source_tool_inputs_are_strict_and_bounded() -> None:
    admitted = canonicalize_pdf_chat_tool_input(
        tool_name="search_external_sources",
        tool_input={
            "query": "descent",
            "sources": ["stacks", "nlab"],
        },
    )
    assert admitted.sources == ("stacks", "nlab")

    wikipedia = canonicalize_pdf_chat_tool_input(
        tool_name="search_external_sources",
        tool_input={"query": "Fixture Author", "sources": ["wikipedia"]},
    )
    assert wikipedia.sources == ("wikipedia",)

    defaults = canonicalize_pdf_chat_tool_input(
        tool_name="search_external_sources",
        tool_input={"query": "groups"},
    )
    assert defaults.sources == ()
    with pytest.raises(ValueError):
        canonicalize_pdf_chat_tool_input(
            tool_name="search_external_sources",
            tool_input={"query": "descent", "limit_per_source": 6},
        )


@pytest.mark.parametrize(
    "path",
    [
        "/documents/e0a5a4a8-6f71-48c8-b91d-33ac8d004733.md",
        "/notes/Éléments – volume 1 (revised).md",
        "/external/arxiv/math%2F0312999.md",
        "/external/arxiv/2012.40076v2.md",
        "/external/nlab/Fixture%20%C4%8Cech%20topic.md",
        "/external/stacks/Z0A1.md",
        "/external/wikipedia/Fixture%20Author%27s%20theorem.md",
    ],
)
def test_read_file_accepts_exact_virtual_paths_and_one_based_windows(path) -> None:
    admitted = canonicalize_pdf_chat_tool_input(
        tool_name="read_file", tool_input={"file_path": path}
    )
    assert admitted.file_path == path
    assert admitted.start_line == 1
    assert admitted.limit == 100
    assert admitted.location is None
    continuation = canonicalize_pdf_chat_tool_input(
        tool_name="read_file",
        tool_input={"file_path": path, "start_line": 35, "limit": 29},
    )
    assert continuation.start_line == 35
    assert continuation.limit == 29


@pytest.mark.parametrize(
    "arguments",
    [
        {"file_path": "/documents/paper.md", "location": {"kind": "page", "page": 40}},
        {
            "file_path": "/documents/paper.md",
            "location": {"kind": "chapter", "heading": "3"},
        },
        {
            "file_path": "/documents/paper.md",
            "location": {"kind": "section", "heading": "3.2 Sheaves"},
        },
        {"location": {"kind": "current"}},
    ],
)
def test_read_file_accepts_typed_pdf_locations_without_invented_lines(
    arguments,
) -> None:
    admitted = canonicalize_pdf_chat_tool_input(
        tool_name="read_file", tool_input=arguments
    )
    assert admitted.location.model_dump() == arguments["location"]
    assert admitted.start_line == 1


def test_ls_accepts_document_and_artifact_inventory_paths() -> None:
    for path in ("/", "/documents/", "/notes/"):
        admitted = canonicalize_pdf_chat_tool_input(
            tool_name="ls", tool_input={"path": path}
        )
        assert admitted.path == path


@pytest.mark.parametrize(
    ("error", "expected_text"),
    (
        (
            ExternalSourceNotFoundError("private stale key"),
            "Source reference was not found",
        ),
        (
            ExternalSourceUnavailableError("private SQL and credential"),
            "temporarily unavailable",
        ),
    ),
)
async def test_virtual_external_source_reader_classifies_recoverable_errors(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_text: str,
) -> None:
    async def authorize(_session_factory, sources):
        return tuple(sources)

    async def fail_fetch(**kwargs):
        del kwargs
        raise error

    monkeypatch.setattr(
        "app.chat.agent.project_files.source_reader.authorize_local_search_sources",
        authorize,
    )
    monkeypatch.setattr(
        "app.chat.agent.project_files.source_reader.external_source_read_impl",
        fail_fetch,
    )
    expected_error = (
        ModelToolUnavailableError
        if isinstance(error, ExternalSourceUnavailableError)
        else ModelToolInputError
    )
    with pytest.raises(expected_error, match=expected_text) as exc_info:
        await read_external_file(
            session_factory=object(),
            settings=get_settings(),
            arxiv_research_service=None,
            context=_pdf_chat_model_call_context(project_id=str(uuid4())),
            source="nlab",
            reference="homotopy",
            start_line=1,
            limit=200,
        )
    if isinstance(error, ExternalSourceNotFoundError):
        assert "file_path" in str(exc_info.value)
    assert "fabricated" not in str(exc_info.value)
    assert "private" not in str(exc_info.value)


async def test_registered_external_source_validation_uses_pydantic_boundary() -> None:
    tools = build_pdf_chat_tools(
        session_factory=object(),  # type: ignore[arg-type]
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
    )
    search = next(tool for tool in tools if tool.name == "search_external_sources")

    with pytest.raises(ValidationError):
        await search.ainvoke(
            _external_source_tool_call(
                "search_external_sources",
                query="   ",
                sources=["nlab"],
            )
        )


def test_search_arxiv_accepts_bounded_bibliographic_filters() -> None:
    admitted = canonicalize_pdf_chat_tool_input(
        tool_name="search_arxiv",
        tool_input={
            "query": "derived categories",
            "authors": ["Fixture Author"],
            "categories": ["math.AG"],
            "submitted_from": "2024-01-01",
            "submitted_until": "2024-12-31",
        },
    )
    assert admitted.authors == ("Fixture Author",)
    assert admitted.categories == ("math.AG",)


def test_search_statements_tool_requires_document_id(
    session_factory,
) -> None:
    search_tool = next(
        item
        for item in _pdf_chat_tools(session_factory)
        if item.name == "search_statements"
    )
    document_id_field = search_tool.args_schema.model_fields["document_id"]

    assert "scope" not in search_tool.args
    assert "document_id" in search_tool.args
    assert document_id_field.is_required() is True
    assert "limit" not in search_tool.args


def test_search_project_tool_requires_two_value_scope_and_hides_limit(
    session_factory,
) -> None:
    retrieve_tool = next(
        item
        for item in _pdf_chat_tools(session_factory)
        if item.name == "search_project"
    )
    scope_field = retrieve_tool.args_schema.model_fields["scope"]
    document_id_field = retrieve_tool.args_schema.model_fields["document_id"]

    assert "scope" in retrieve_tool.args
    assert scope_field.is_required() is True
    assert "document_id" in retrieve_tool.args
    assert document_id_field.is_required() is False
    assert document_id_field.default is None
    assert "limit" not in retrieve_tool.args
    schema = retrieve_tool.tool_call_schema.model_json_schema()
    assert schema["properties"]["scope"]["enum"] == ["project", "document"]


def test_search_project_normalizes_project_scope_and_rejects_limit() -> None:
    admitted = canonicalize_pdf_chat_tool_input(
        tool_name="search_project",
        tool_input={
            "query": "bounded",
            "scope": "project",
            "document_id": "stray-id",
        },
    )
    assert admitted.document_id is None
    assert admitted.model_dump(exclude_defaults=True) == {
        "query": "bounded",
        "scope": "project",
    }

    with pytest.raises(ValueError, match="unexpected fields: limit"):
        canonicalize_pdf_chat_tool_input(
            tool_name="search_project",
            tool_input={"query": "unbounded", "scope": "project", "limit": 5},
        )


@pytest.mark.parametrize(
    "spelling",
    [
        "E0A5A4A8-6F71-48C8-B91D-33AC8D004733",
        "{e0a5a4a8-6f71-48c8-b91d-33ac8d004733}",
        "e0a5a4a86f7148c8b91d33ac8d004733",
    ],
)
@pytest.mark.parametrize(
    "tool_name, extra",
    [
        ("search_project", {"query": "bounded", "scope": "document"}),
        ("search_statements", {"query": "Theorem 1"}),
    ],
)
def test_project_document_tool_inputs_canonicalize_uuid_spellings(
    tool_name: str,
    extra: dict[str, object],
    spelling: str,
) -> None:
    admitted = canonicalize_pdf_chat_tool_input(
        tool_name=tool_name,
        tool_input={**extra, "document_id": spelling},
    )

    assert admitted.document_id == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"


@pytest.mark.parametrize(
    "tool_name, extra",
    [
        ("search_project", {"query": "bounded", "scope": "document"}),
        ("search_statements", {"query": "Theorem 1"}),
    ],
)
def test_project_document_tool_inputs_reject_surrounding_whitespace(
    tool_name: str,
    extra: dict[str, object],
) -> None:
    with pytest.raises(ValidationError, match="document_id"):
        canonicalize_pdf_chat_tool_input(
            tool_name=tool_name,
            tool_input={
                **extra,
                "document_id": " e0a5a4a8-6f71-48c8-b91d-33ac8d004733 ",
            },
        )


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"file_path": "paper.pdf"},
        {"file_path": "   "},
        {"file_path": True},
        {"file_path": "/documents/paper.md", "start_line": True},
        {"file_path": "/documents/paper.md", "start_line": 0},
        {"file_path": "/documents/paper.md", "start_line": -1},
        {"file_path": "/documents/paper.md", "limit": "100"},
        {"file_path": "/documents/paper.md", "location": {"kind": "page", "page": 0}},
        {
            "file_path": "/documents/paper.md",
            "location": {"kind": "page", "page": True},
        },
        {
            "file_path": "/documents/paper.md",
            "location": {"kind": "page", "page": "40"},
        },
        {
            "file_path": "/documents/paper.md",
            "location": {"kind": "chapter", "heading": ""},
        },
        {
            "file_path": "/documents/paper.md",
            "location": {"kind": "section", "heading": 3},
        },
        {"file_path": "/documents/paper.md", "location": {"kind": "unknown"}},
        {
            "file_path": "/documents/paper.md",
            "location": {"kind": "current", "page": 1},
        },
        {
            "file_path": "/documents/paper.md",
            "start_line": 40,
            "location": {"kind": "page", "page": 40},
        },
        {"location": {"kind": "page", "page": 40}},
    ],
)
def test_read_file_rejects_invalid_public_arguments_and_locations(arguments) -> None:
    with pytest.raises(ValidationError):
        canonicalize_pdf_chat_tool_input(tool_name="read_file", tool_input=arguments)


def test_search_project_tool_guides_query_rewriting(session_factory) -> None:
    tools = _authorized_model_tools(
        _pdf_chat_tools(session_factory),
        ExternalSourceAuthorizationSnapshot(enabled_sources=frozenset()),
    )
    retrieve_tool = next(item for item in tools if item.name == "search_project")
    query = convert_to_openai_tool(retrieve_tool)["function"]["parameters"][
        "properties"
    ]["query"]
    description = query["description"].lower()
    assert "preserve the user's intent" in description
    assert "concrete entities" in description
    assert "retrieval-focused" in description
    assert "no markdown, prose, or explanations" in description


def test_read_file_rejects_obsolete_offset_argument() -> None:
    with pytest.raises(ValueError, match="unexpected fields: offset"):
        canonicalize_pdf_chat_tool_input(
            tool_name="read_file",
            tool_input={"file_path": "/documents/paper.md", "offset": 0},
        )
