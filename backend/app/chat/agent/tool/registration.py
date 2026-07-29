"""Register PDF chat tools and their model-facing instructions."""

from __future__ import annotations

from functools import cache
import json
from typing import Any

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool
from pydantic import ConfigDict, StrictStr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.assistant_payloads import (
    AssistantNoToolInput,
    AssistantReadFileInput,
    AssistantRetrieveProjectContextInput,
    AssistantStatementSearchInput,
    AssistantToolInput,
    PositiveStrictInt,
    RetrievalTarget,
)
from app.chat.context.read_file_limits import DEFAULT_READ_FILE_LIMIT
from app.chat.agent.tool.document_target import (
    resolve_read_file_document_id,
    resolve_retrieval_document_id,
    resolve_statement_search_document_id,
)
from app.chat.agent.tool.project_documents import list_project_documents_impl
from app.chat.agent.tool.read_file import read_file_with_sources_impl
from app.chat.agent.tool.retrieval import retrieve_project_context_impl
from app.chat.agent.tool.statement_search import statement_search_impl
from app.chat.agent.tool.runtime import PdfChatToolRuntime
from app.chat.agent.tool.types import (
    ProjectDocumentToolResult,
    ReadFileResult,
    RetrievalSourceArtifact,
)
from app.chat.context.types import PdfChatModelCallContext
from app.core.config import Settings
from app.rag.embeddings import EmbeddingRuntime
from app.statement_index.types import StatementSearchSourceArtifact


ListProjectDocumentsInput = AssistantNoToolInput
RetrieveProjectContextInput = AssistantRetrieveProjectContextInput
StatementSearchInput = AssistantStatementSearchInput
ReadFileInput = AssistantReadFileInput


class _ListProjectDocumentsRuntimeInput(ListProjectDocumentsInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _RetrieveProjectContextRuntimeInput(RetrieveProjectContextInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _StatementSearchRuntimeInput(StatementSearchInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _ReadFileRuntimeInput(ReadFileInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


def canonicalize_pdf_chat_tool_input(
    *,
    tool_name: str,
    tool_input: dict[str, Any],
) -> AssistantToolInput:
    """Admit provider arguments through the model-bound tool contract."""

    input_schema = _pdf_chat_tool_input_schemas().get(tool_name)
    if input_schema is None:
        raise ValueError(f"Unsupported PDF chat tool {tool_name!r}.")
    unexpected_fields = sorted(set(tool_input) - set(input_schema.model_fields))
    if unexpected_fields:
        formatted_fields = ", ".join(unexpected_fields)
        raise ValueError(
            f"{tool_name} input has unexpected fields: {formatted_fields}."
        )
    return input_schema.model_validate(tool_input)


@cache
def _pdf_chat_tool_input_schemas() -> dict[str, type[AssistantToolInput]]:
    """Return the runtime-free schemas shared with registered tool contracts."""

    return {
        "list_project_documents": ListProjectDocumentsInput,
        "retrieve_project_context": RetrieveProjectContextInput,
        "statement_search": StatementSearchInput,
        "read_file": ReadFileInput,
    }


def build_pdf_chat_tools(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    embedding_runtime: EmbeddingRuntime,
) -> list[BaseTool]:
    """Build fresh LangChain tools whose docstrings are model instructions."""

    @tool(args_schema=_ListProjectDocumentsRuntimeInput)
    async def list_project_documents(
        runtime: ToolRuntime[PdfChatModelCallContext],
    ) -> list[ProjectDocumentToolResult]:
        """List the documents available in the current project."""
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        return await list_project_documents_impl(
            session_factory=tool_runtime.session_factory,
            project_id=tool_runtime.project_id,
        )

    @tool(
        args_schema=_RetrieveProjectContextRuntimeInput,
        response_format="content_and_artifact",
    )
    async def retrieve_project_context(
        query: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        scope: RetrievalTarget | None = None,
        document_id: StrictStr | None = None,
        limit: PositiveStrictInt = 5,
    ) -> tuple[str, RetrievalSourceArtifact]:
        """Retrieve project chunks using scope='project', 'current_pdf', or 'document'.

        Write the query for document retrieval, not conversation. Preserve the
        user's intent, improve retrieval with concrete entities, acronyms,
        project names, tools, people, theorem names, and document-specific terms
        when helpful, keep it concise and retrieval-focused, and do not include
        markdown, prose, or explanations in the query.
        """
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        resolved_document_id = resolve_retrieval_document_id(
            tool_runtime.context,
            scope,
            document_id,
        )
        model_result, artifact = await retrieve_project_context_impl(
            session_factory=tool_runtime.session_factory,
            settings=settings,
            embedding_runtime=embedding_runtime,
            project_id=tool_runtime.project_id,
            query=query,
            document_id=resolved_document_id,
            limit=limit,
            tool_call_id=tool_runtime.tool_call_id,
        )
        return json.dumps(model_result), artifact

    @tool(
        args_schema=_StatementSearchRuntimeInput,
        response_format="content_and_artifact",
    )
    async def statement_search(
        query: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        document_id: StrictStr | None = None,
    ) -> tuple[str, StatementSearchSourceArtifact | None]:
        """Look up one indexed statement by theorem/lemma/proposition name.

        Pass a statement name from retrieved metadata or references, such as
        'theorem 4.5'. Searches the current PDF by default; pass document_id
        after choosing another project document. Returns full statement/proof
        text and compact relationship names for the close/exact name match, or
        null when no matching statement name exists.
        """
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        resolved_document_id = resolve_statement_search_document_id(
            tool_runtime.context,
            document_id,
        )
        result = await statement_search_impl(
            session_factory=tool_runtime.session_factory,
            project_id=tool_runtime.project_id,
            query=query,
            document_id=resolved_document_id,
            tool_call_id=tool_runtime.tool_call_id,
        )
        if result is None:
            return json.dumps(None), None
        model_result, artifact = result
        return json.dumps(model_result), artifact

    @tool(args_schema=_ReadFileRuntimeInput, response_format="content_and_artifact")
    async def read_file(
        runtime: ToolRuntime[PdfChatModelCallContext],
        document_id: StrictStr | None = None,
        offset: PositiveStrictInt = 1,
        limit: PositiveStrictInt = DEFAULT_READ_FILE_LIMIT,
    ) -> tuple[ReadFileResult, RetrievalSourceArtifact]:
        """Read OCR markdown lines for a project PDF using 1-indexed pagination."""
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        resolved_document_id = resolve_read_file_document_id(
            tool_runtime.context,
            document_id,
        )
        return await read_file_with_sources_impl(
            session_factory=tool_runtime.session_factory,
            project_id=tool_runtime.project_id,
            document_id=resolved_document_id,
            offset=offset,
            limit=limit,
            tool_call_id=tool_runtime.tool_call_id,
        )

    return [
        list_project_documents,
        retrieve_project_context,
        statement_search,
        read_file,
    ]
