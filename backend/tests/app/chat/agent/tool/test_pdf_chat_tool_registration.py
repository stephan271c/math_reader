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
from app.chat.agent.tool.registration import (
    build_pdf_chat_tools,
    canonicalize_pdf_chat_tool_input,
)
from app.chat.agent.tool.read_file import (
    DocumentTextUnavailableError,
)
from app.chat.agent.tool.errors import ModelToolInputError, ModelToolUnavailableError
from app.chat.context.read_file_limits import MAX_READ_FILE_LIMIT
from app.core.config import get_settings
from app.external_sources.contracts import ExternalSourceReadReference
from app.external_sources.errors import (
    ExternalSourceHandleError,
    ExternalSourceNotFoundError,
    ExternalSourceUnavailableError,
)
from app.external_sources.models import ExternalSourcePreferenceSource
from app.external_sources.read_refs import ExternalSourceReadRefCodec
from tests.app.chat_agent_helpers import _pdf_chat_model_call_context
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


def _pdf_chat_tools(session_factory):
    return build_pdf_chat_tools(
        session_factory=session_factory,
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
    )


def _external_source_tool_call(name: str, **arguments: object) -> dict[str, object]:
    runtime = ToolRuntime(
        state={},
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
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


def _read_ref(source: str = "nlab") -> str:
    settings = get_settings()
    return ExternalSourceReadRefCodec(settings.llm_secret_encryption_key).seal(
        ExternalSourceReadReference(
            source=source,  # type: ignore[arg-type]
            document_id=uuid4(),
            content_hash="a" * 64,
            first_line=1,
        )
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

    assert tool_names == set(PDF_CHAT_TOOL_INPUT_TYPES)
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

    nullable_string = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    nullable_date = {
        "anyOf": [
            {"format": "date", "type": "string"},
            {"type": "null"},
        ],
        "default": None,
    }
    assert schemas == {
        "list_project_documents": {
            "additionalProperties": False,
            "properties": {},
            "type": "object",
        },
        "retrieve_project_context": {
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
        "statement_search": {
            "additionalProperties": False,
            "properties": {
                "document_id": {"type": "string"},
                "query": {"type": "string"},
            },
            "required": ["query", "document_id"],
            "type": "object",
        },
        "read_file": {
            "additionalProperties": False,
            "properties": {
                "document_id": {"type": "string"},
                "limit": {
                    "default": 200,
                    "maximum": 2000,
                    "minimum": 1,
                    "type": "integer",
                },
                "offset": {
                    "default": 1,
                    "minimum": 1,
                    "type": "integer",
                },
            },
            "required": ["document_id"],
            "type": "object",
        },
        "external_source_search": {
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
        "external_source_fetch": {
            "additionalProperties": False,
            "properties": {
                "read_ref": {
                    "maxLength": 512,
                    "minLength": 1,
                    "type": "string",
                }
            },
            "required": ["read_ref"],
            "type": "object",
        },
        "arxiv_search": {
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
        "arxiv_read": {
            "additionalProperties": False,
            "properties": {
                "limit": {
                    "default": 200,
                    "maximum": 2000,
                    "minimum": 1,
                    "type": "integer",
                },
                "offset": {
                    "default": 1,
                    "minimum": 1,
                    "type": "integer",
                },
                "versioned_arxiv_id": {
                    "maxLength": 72,
                    "minLength": 1,
                    "type": "string",
                },
            },
            "required": ["versioned_arxiv_id"],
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
        "start_line",
        "end_line",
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
        ("list_project_documents", {}),
        ("retrieve_project_context", {"query": "q", "scope": "project"}),
        (
            "statement_search",
            {"query": "Theorem 1", "document_id": "doc-1"},
        ),
        ("read_file", {"document_id": "doc-1"}),
        ("external_source_search", {"query": "q"}),
        ("external_source_fetch", {"read_ref": "opaque"}),
        ("arxiv_search", {"query": "q"}),
        ("arxiv_read", {"versioned_arxiv_id": "2012.40076v2"}),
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
        tool_name="external_source_search",
        tool_input={
            "query": "descent",
            "sources": ["stacks", "nlab"],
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


def test_external_source_fetch_accepts_only_one_opaque_read_ref(
    session_factory,
) -> None:
    fetch_tool = next(
        item
        for item in _pdf_chat_tools(session_factory)
        if item.name == "external_source_fetch"
    )

    assert set(fetch_tool.args) == {"read_ref"}
    read_ref = _read_ref()
    admitted = canonicalize_pdf_chat_tool_input(
        tool_name="external_source_fetch",
        tool_input={"read_ref": read_ref},
    )
    assert admitted.read_ref == read_ref


@pytest.mark.parametrize(
    ("error", "expected_text"),
    (
        (ExternalSourceHandleError("private page title"), "invalid, expired, or stale"),
        (
            ExternalSourceNotFoundError("private stale key"),
            "invalid, expired, or stale",
        ),
        (
            ExternalSourceUnavailableError("private SQL and credential"),
            "temporarily unavailable",
        ),
    ),
)
async def test_registered_external_source_fetch_classifies_recoverable_errors(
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
        "app.chat.agent.tool.registration.authorize_local_search_sources",
        authorize,
    )
    monkeypatch.setattr(
        "app.chat.agent.tool.registration.external_source_fetch_impl",
        fail_fetch,
    )
    fetch = next(
        tool
        for tool in build_pdf_chat_tools(
            session_factory=object(),  # type: ignore[arg-type]
            settings=get_settings(),
            embedding_runtime=StubEmbeddingRuntime(),
        )
        if tool.name == "external_source_fetch"
    )

    expected_error = (
        ModelToolUnavailableError
        if isinstance(error, ExternalSourceUnavailableError)
        else ModelToolInputError
    )
    with pytest.raises(expected_error, match=expected_text) as exc_info:
        await fetch.ainvoke(
            _external_source_tool_call(
                "external_source_fetch",
                read_ref=_read_ref(),
            )
        )
    assert "external_source_search" in str(exc_info.value)
    assert "fabricated" not in str(exc_info.value)
    assert "private" not in str(exc_info.value)


async def test_registered_external_source_validation_uses_pydantic_boundary() -> None:
    tools = build_pdf_chat_tools(
        session_factory=object(),  # type: ignore[arg-type]
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
    )
    search = next(tool for tool in tools if tool.name == "external_source_search")
    fetch = next(tool for tool in tools if tool.name == "external_source_fetch")

    with pytest.raises(ValidationError):
        await search.ainvoke(
            _external_source_tool_call(
                "external_source_search",
                query="   ",
                sources=["nlab"],
            )
        )
    with pytest.raises(ValidationError):
        await fetch.ainvoke(
            _external_source_tool_call(
                "external_source_fetch",
                read_ref="",
            )
        )


async def test_registered_read_file_unavailability_is_classified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def unavailable(**kwargs):
        del kwargs
        raise DocumentTextUnavailableError("private PDF parser details")

    monkeypatch.setattr(
        "app.chat.agent.tool.registration.read_file_with_sources_impl",
        unavailable,
    )
    read_file = next(
        tool
        for tool in build_pdf_chat_tools(
            session_factory=object(),  # type: ignore[arg-type]
            settings=get_settings(),
            embedding_runtime=StubEmbeddingRuntime(),
        )
        if tool.name == "read_file"
    )

    with pytest.raises(ModelToolUnavailableError):
        await read_file.ainvoke(
            _external_source_tool_call("read_file", document_id=str(uuid4()))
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
        },
    )
    assert admitted.authors == ("Noether",)
    assert admitted.categories == ("math.AG",)

    canonicalize_pdf_chat_tool_input(
        tool_name="arxiv_read",
        tool_input={"versioned_arxiv_id": "2012.40076v2", "limit": 2_000},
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
                "limit": 2_001,
            },
        )
    with pytest.raises(ValueError, match="unexpected fields"):
        canonicalize_pdf_chat_tool_input(
            tool_name="arxiv_read",
            tool_input={
                "versioned_arxiv_id": "2012.40076v2",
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


def test_statement_search_tool_requires_document_id(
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
    assert document_id_field.is_required() is True
    assert "limit" not in search_tool.args


def test_retrieve_project_context_tool_requires_two_value_scope_and_hides_limit(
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
    assert scope_field.is_required() is True
    assert "document_id" in retrieve_tool.args
    assert document_id_field.is_required() is False
    assert document_id_field.default is None
    assert "limit" not in retrieve_tool.args
    schema = retrieve_tool.tool_call_schema.model_json_schema()
    assert schema["properties"]["scope"]["enum"] == ["project", "document"]


def test_retrieve_project_context_normalizes_project_scope_and_rejects_limit() -> None:
    admitted = canonicalize_pdf_chat_tool_input(
        tool_name="retrieve_project_context",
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
            tool_name="retrieve_project_context",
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
        ("retrieve_project_context", {"query": "bounded", "scope": "document"}),
        ("statement_search", {"query": "Theorem 1"}),
        ("read_file", {}),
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
        ("retrieve_project_context", {"query": "bounded", "scope": "document"}),
        ("statement_search", {"query": "Theorem 1"}),
        ("read_file", {}),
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


def test_read_file_tool_requires_document_and_rejects_limit_above_public_maximum() -> (
    None
):
    document_id = str(uuid4())
    assert (
        canonicalize_pdf_chat_tool_input(
            tool_name="read_file",
            tool_input={"document_id": document_id, "limit": MAX_READ_FILE_LIMIT},
        ).limit
        == MAX_READ_FILE_LIMIT
    )

    with pytest.raises(
        ValueError, match=f"less than or equal to {MAX_READ_FILE_LIMIT}"
    ):
        canonicalize_pdf_chat_tool_input(
            tool_name="read_file",
            tool_input={
                "document_id": document_id,
                "limit": MAX_READ_FILE_LIMIT + 1,
            },
        )

    with pytest.raises(ValidationError, match="document_id"):
        canonicalize_pdf_chat_tool_input(
            tool_name="read_file",
            tool_input={},
        )

    with pytest.raises(ValidationError, match="document_id"):
        canonicalize_pdf_chat_tool_input(
            tool_name="statement_search",
            tool_input={"query": "Theorem 1"},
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
