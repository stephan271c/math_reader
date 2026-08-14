"""Register PDF chat tools and their model-facing instructions."""

from __future__ import annotations

from datetime import date
from functools import cache
import json
from typing import Any

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool, ToolException
from pydantic import ConfigDict, StrictStr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.assistant_payloads import (
    ArxivReadMaxChars,
    ArxivSearchLimit,
    AssistantArxivReadInput,
    AssistantArxivSearchInput,
    AssistantNoToolInput,
    AssistantReadFileInput,
    AssistantReferenceFetchInput,
    AssistantReferenceSearchInput,
    AssistantRetrieveProjectContextInput,
    AssistantStatementSearchInput,
    AssistantToolInput,
    PositiveStrictInt,
    REFERENCE_FETCH_DEFAULT_MAX_CHARS,
    REFERENCE_SEARCH_MAX_RESULTS_PER_SOURCE,
    ReferenceFetchMaxChars,
    ReferenceCorpusSourceName,
    ReferenceSearchLimit,
    RetrievalLimit,
    RetrievalTarget,
)
from app.arxiv.research import ArxivResearchService
from app.chat.agent.tool.arxiv import (
    ARXIV_READ_VALIDATION_ERROR_MESSAGE,
    ARXIV_RECOVERABLE_TOOL_ERRORS,
    ARXIV_SEARCH_VALIDATION_ERROR_MESSAGE,
    arxiv_read_impl,
    arxiv_search_impl,
    arxiv_tool_error_message,
)
from app.chat.context.read_file_limits import DEFAULT_READ_FILE_LIMIT
from app.chat.agent.tool.document_target import (
    resolve_read_file_document_id,
    resolve_retrieval_document_id,
    resolve_statement_search_document_id,
)
from app.chat.agent.tool.project_documents import list_project_documents_impl
from app.chat.agent.tool.read_file import read_file_with_sources_impl
from app.chat.agent.tool.reference import reference_fetch_impl, reference_search_impl
from app.chat.agent.tool.retrieval import retrieve_project_context_impl
from app.chat.agent.tool.statement_search import statement_search_impl
from app.chat.agent.tool.runtime import PdfChatToolRuntime
from app.chat.agent.tool.types import (
    ProjectDocumentsToolResult,
    ReadFileResult,
    RetrievalSourceArtifact,
    ReferenceToolArtifact,
)
from app.chat.context.types import PdfChatModelCallContext
from app.core.config import Settings
from app.rag.embeddings import EmbeddingRuntime
from app.references.wikipedia import LazyWikipediaZimAdapter
from app.statement_index.types import StatementSearchSourceArtifact


ListProjectDocumentsInput = AssistantNoToolInput
RetrieveProjectContextInput = AssistantRetrieveProjectContextInput
StatementSearchInput = AssistantStatementSearchInput
ReadFileInput = AssistantReadFileInput
ReferenceSearchInput = AssistantReferenceSearchInput
ReferenceFetchInput = AssistantReferenceFetchInput
ArxivSearchInput = AssistantArxivSearchInput
ArxivReadInput = AssistantArxivReadInput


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


class _ReferenceSearchRuntimeInput(ReferenceSearchInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _ReferenceFetchRuntimeInput(ReferenceFetchInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _ArxivSearchRuntimeInput(ArxivSearchInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _ArxivReadRuntimeInput(ArxivReadInput):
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
        "reference_search": ReferenceSearchInput,
        "reference_fetch": ReferenceFetchInput,
        "arxiv_search": ArxivSearchInput,
        "arxiv_read": ArxivReadInput,
    }


def build_pdf_chat_tools(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    embedding_runtime: EmbeddingRuntime,
    arxiv_research_service: ArxivResearchService | None = None,
) -> list[BaseTool]:
    """Build fresh LangChain tools whose docstrings are model instructions."""

    wikipedia_adapter = LazyWikipediaZimAdapter(settings.reference_wikipedia_zim_path)

    @tool(args_schema=_ListProjectDocumentsRuntimeInput)
    async def list_project_documents(
        runtime: ToolRuntime[PdfChatModelCallContext],
    ) -> ProjectDocumentsToolResult:
        """List a bounded set of documents available in the current project."""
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
        limit: RetrievalLimit = 5,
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
        )

    @tool(
        args_schema=_ReferenceSearchRuntimeInput,
        response_format="content_and_artifact",
    )
    async def reference_search(
        query: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        sources: tuple[ReferenceCorpusSourceName, ...] = (
            "nlab",
            "stacks",
            "wikipedia",
        ),
        limit_per_source: ReferenceSearchLimit = (
            REFERENCE_SEARCH_MAX_RESULTS_PER_SOURCE
        ),
    ) -> tuple[str, ReferenceToolArtifact]:
        """Search exact source passages in local nLab, Stacks, and Wikipedia.

        Choose one or more sources. Results are grouped by source and include
        an article_id accepted by reference_fetch. A failed source is reported
        independently and does not discard successful results from another.
        """
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        model_result, artifact = await reference_search_impl(
            session_factory=tool_runtime.session_factory,
            query=query,
            sources=sources,
            limit_per_source=limit_per_source,
            wikipedia_adapter=wikipedia_adapter,
        )
        return json.dumps(model_result), artifact

    @tool(
        args_schema=_ReferenceFetchRuntimeInput,
        response_format="content_and_artifact",
    )
    async def reference_fetch(
        article_id: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        section_id: StrictStr | None = None,
        cursor: StrictStr | None = None,
        navigation_cursor: StrictStr | None = None,
        max_chars: ReferenceFetchMaxChars = REFERENCE_FETCH_DEFAULT_MAX_CHARS,
    ) -> tuple[str, ReferenceToolArtifact]:
        """Read a bounded stored reference article or structural section.

        Pass only an article_id from reference_search. Use a returned section_id
        to navigate, next_cursor to continue the same exact content window, or
        next_navigation_cursor to continue the separate section listing.
        This tool never fetches an arbitrary URL or a project PDF.
        """
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        model_result, artifact = await reference_fetch_impl(
            session_factory=tool_runtime.session_factory,
            article_id=article_id,
            section_id=section_id,
            cursor=cursor,
            navigation_cursor=navigation_cursor,
            max_chars=max_chars,
            wikipedia_adapter=wikipedia_adapter,
        )
        return json.dumps(model_result), artifact

    @tool(args_schema=_ArxivSearchRuntimeInput, response_format="content_and_artifact")
    async def arxiv_search(
        query: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        authors: tuple[StrictStr, ...] = (),
        categories: tuple[StrictStr, ...] = (),
        submitted_from: date | None = None,
        submitted_until: date | None = None,
        limit: ArxivSearchLimit = 5,
    ) -> tuple[str, ReferenceToolArtifact]:
        """Search official arXiv metadata with bounded optional filters.

        Results retain arXiv relevance order. Use a returned exact versioned
        arXiv ID with arxiv_read; never pass a URL to the read tool.
        """
        del runtime
        if arxiv_research_service is None:
            raise RuntimeError("arXiv research service is unavailable")
        try:
            content, artifact = await arxiv_search_impl(
                service=arxiv_research_service,
                query=query,
                authors=authors,
                categories=categories,
                submitted_from=submitted_from,
                submitted_until=submitted_until,
                limit=limit,
            )
        except ARXIV_RECOVERABLE_TOOL_ERRORS as exc:
            raise ToolException(arxiv_tool_error_message(exc)) from exc
        return json.dumps(content), artifact

    @tool(args_schema=_ArxivReadRuntimeInput, response_format="content_and_artifact")
    async def arxiv_read(
        versioned_arxiv_id: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        section_id: StrictStr | None = None,
        cursor: StrictStr | None = None,
        max_chars: ArxivReadMaxChars = 8_000,
    ) -> tuple[str, ReferenceToolArtifact]:
        """Read bounded HTML-derived Markdown for one exact versioned arXiv ID.

        Pass only a bare versioned ID from arxiv_search. Use section_id to
        navigate or the opaque cursor to continue; arbitrary URLs are rejected.
        """
        del runtime
        if arxiv_research_service is None:
            raise RuntimeError("arXiv research service is unavailable")
        try:
            content, artifact = await arxiv_read_impl(
                service=arxiv_research_service,
                versioned_arxiv_id=versioned_arxiv_id,
                section_id=section_id,
                cursor=cursor,
                max_chars=max_chars,
            )
        except ARXIV_RECOVERABLE_TOOL_ERRORS as exc:
            raise ToolException(arxiv_tool_error_message(exc)) from exc
        return json.dumps(content), artifact

    arxiv_search.handle_tool_error = True
    arxiv_search.handle_validation_error = ARXIV_SEARCH_VALIDATION_ERROR_MESSAGE
    arxiv_read.handle_tool_error = True
    arxiv_read.handle_validation_error = ARXIV_READ_VALIDATION_ERROR_MESSAGE

    return [
        list_project_documents,
        retrieve_project_context,
        statement_search,
        read_file,
        reference_search,
        reference_fetch,
        arxiv_search,
        arxiv_read,
    ]
