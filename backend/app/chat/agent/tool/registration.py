from __future__ import annotations

from collections.abc import Callable
import json

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.read_file_limits import DEFAULT_READ_FILE_LIMIT
from app.chat.agent.tool.read_file import read_file_impl
from app.chat.agent.tool.retrieval import retrieve_project_context_impl
from app.chat.agent.tool.scope import (
    RetrievalScope,
    context_to_scope,
    list_project_documents_impl,
    resolve_read_file_document_id,
    resolve_retrieval_document_id,
    resolve_statement_search_document_id,
)
from app.chat.agent.tool.statement_search import statement_search_impl
from app.chat.agent.tool.types import (
    ProjectDocumentToolResult,
    ReadFileResult,
    RetrievalSourceArtifact,
)
from app.chat.context.types import PdfChatContext
from app.db.session import get_session_factory
from app.statement_index.types import StatementSearchSourceArtifact


def build_pdf_chat_tools(
    *,
    session_factory_provider: Callable[
        [], async_sessionmaker[AsyncSession]
    ] = get_session_factory,
) -> list[BaseTool]:
    @tool
    async def list_project_documents(
        runtime: ToolRuntime[PdfChatContext],
    ) -> list[ProjectDocumentToolResult]:
        """List the documents available in the current project."""
        scope = context_to_scope(runtime.context)
        documents = await list_project_documents_impl(
            session_factory=session_factory_provider(),
            scope=scope,
        )
        return [
            {
                "id": document.id,
                "title": document.title,
                "status": document.status,
            }
            for document in documents
        ]

    @tool(response_format="content_and_artifact")
    async def retrieve_project_context(
        query: str,
        runtime: ToolRuntime[PdfChatContext],
        scope: RetrievalScope | None = None,
        document_id: str | None = None,
        limit: int = 5,
    ) -> tuple[str, RetrievalSourceArtifact]:
        """Retrieve project chunks using scope='project', 'current_pdf', or 'document'.

        Write the query for document retrieval, not conversation. Preserve the
        user's intent, improve retrieval with concrete entities, acronyms,
        project names, tools, people, theorem names, and document-specific terms
        when helpful, keep it concise and retrieval-focused, and do not include
        markdown, prose, or explanations in the query.
        """
        context = runtime.context
        resolved_document_id = resolve_retrieval_document_id(
            context, scope, document_id
        )
        chat_scope = context_to_scope(context)
        model_result, artifact = await retrieve_project_context_impl(
            session_factory=session_factory_provider(),
            scope=chat_scope,
            query=query,
            document_id=resolved_document_id,
            limit=limit,
            tool_call_id=runtime.tool_call_id,
        )
        return json.dumps(model_result), artifact

    @tool(response_format="content_and_artifact")
    async def statement_search(
        query: str,
        runtime: ToolRuntime[PdfChatContext],
        document_id: str | None = None,
    ) -> tuple[str, StatementSearchSourceArtifact | None]:
        """Look up one indexed statement by theorem/lemma/proposition name.

        Pass a statement name from retrieved metadata or references, such as
        'theorem 4.5'. Searches the current PDF by default; pass document_id
        after choosing another project document. Returns full statement/proof
        text and compact relationship names for the close/exact name match, or
        null when no matching statement name exists.
        """
        context = runtime.context
        resolved_document_id = resolve_statement_search_document_id(
            context, document_id
        )
        chat_scope = context_to_scope(context)
        result = await statement_search_impl(
            session_factory=session_factory_provider(),
            scope=chat_scope,
            query=query,
            document_id=resolved_document_id,
            tool_call_id=runtime.tool_call_id,
        )
        if result is None:
            return json.dumps(None), None
        model_result, artifact = result
        return json.dumps(model_result), artifact

    @tool
    async def read_file(
        runtime: ToolRuntime[PdfChatContext],
        document_id: str | None = None,
        offset: int = 1,
        limit: int = DEFAULT_READ_FILE_LIMIT,
    ) -> ReadFileResult:
        """Read OCR markdown lines for a project PDF using 1-indexed pagination."""
        context = runtime.context
        resolved_document_id = resolve_read_file_document_id(context, document_id)
        chat_scope = context_to_scope(context)
        return await read_file_impl(
            session_factory=session_factory_provider(),
            scope=chat_scope,
            document_id=resolved_document_id,
            offset=offset,
            limit=limit,
        )

    return [
        list_project_documents,
        retrieve_project_context,
        statement_search,
        read_file,
    ]
