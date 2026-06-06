from __future__ import annotations


import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import tool

import app.chat.agent.pdf_chat as pdf_chat_module
from app.chat.agent.runtime_config import (
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
    pdf_chat_agent_config,
)
from app.chat.agent.tool.registration import build_pdf_chat_tools
from app.chat.agent.tool.scope import (
    resolve_read_file_document_id,
    resolve_retrieval_document_id,
    resolve_statement_search_document_id,
)


from tests.app.chat_agent_helpers import _pdf_chat_context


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


def test_pdf_chat_agent_config_uses_current_checkpoint_namespace() -> None:
    config = pdf_chat_agent_config(
        "thread-id",
        checkpoint_id="checkpoint-id",
        turn_id="turn-id",
    )

    assert config["configurable"] == {
        "thread_id": f"{PDF_CHAT_CHECKPOINT_NS}:thread-id",
        "checkpoint_id": "checkpoint-id",
    }
    assert config["metadata"] == {
        CHAT_THREAD_ID_METADATA_KEY: "thread-id",
        PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
        CHAT_TURN_ID_METADATA_KEY: "turn-id",
    }


def test_pdf_chat_tools_do_not_include_selection_inspection_tool() -> None:
    tool_names = {item.name for item in build_pdf_chat_tools()}

    assert "inspect_active_selection" not in tool_names
    assert tool_names == {
        "list_project_documents",
        "retrieve_project_context",
        "statement_search",
        "read_file",
    }


def test_statement_search_tool_accepts_optional_document_id_only() -> None:
    search_tool = next(
        item for item in build_pdf_chat_tools() if item.name == "statement_search"
    )
    document_id_field = search_tool.args_schema.model_fields["document_id"]

    assert "scope" not in search_tool.args
    assert "document_id" in search_tool.args
    assert document_id_field.is_required() is False
    assert document_id_field.default is None
    assert "limit" not in search_tool.args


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


def test_retrieve_project_context_tool_guides_query_rewriting() -> None:
    retrieve_tool = next(
        item
        for item in build_pdf_chat_tools()
        if item.name == "retrieve_project_context"
    )
    description = " ".join(retrieve_tool.description.lower().split())

    assert "preserve the user's intent" in description
    assert "concrete entities" in description
    assert "concise and retrieval-focused" in description
    assert "do not include" in description
    assert "markdown, prose, or explanations" in description


def test_resolve_retrieval_document_id_handles_project_and_document_scope() -> None:
    context = _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
    )

    assert resolve_retrieval_document_id(context, None, None) is None
    assert (
        resolve_retrieval_document_id(
            context, None, " e0a5a4a8-6f71-48c8-b91d-33ac8d004733 "
        )
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )
    assert resolve_retrieval_document_id(context, "project", None) is None
    assert (
        resolve_retrieval_document_id(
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
        resolve_retrieval_document_id(context, "current_pdf", None)
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )


def test_resolve_statement_search_document_id_defaults_to_current_pdf() -> None:
    context = _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
        current_pdf_document_id=" e0a5a4a8-6f71-48c8-b91d-33ac8d004733 ",
    )

    assert (
        resolve_statement_search_document_id(context, None)
        == "e0a5a4a8-6f71-48c8-b91d-33ac8d004733"
    )
    assert (
        resolve_statement_search_document_id(
            context,
            " f425c6d4-84a6-4fd8-a8e0-a3bb08d1e1a0 ",
        )
        == "f425c6d4-84a6-4fd8-a8e0-a3bb08d1e1a0"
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
        resolve_retrieval_document_id(context, scope, document_id)  # type: ignore[arg-type]


def test_resolve_statement_search_document_id_requires_document_without_current_pdf() -> (
    None
):
    with pytest.raises(ValueError, match="Provide document_id explicitly"):
        resolve_statement_search_document_id(
            _pdf_chat_context(
                project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            ),
            None,
        )


def test_read_file_requires_document_id_without_current_pdf() -> None:
    with pytest.raises(ValueError, match="Provide document_id explicitly"):
        resolve_read_file_document_id(
            _pdf_chat_context(
                project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            ),
            None,
        )
