"""Register PDF chat tools and their model-facing instructions."""

from __future__ import annotations

from datetime import date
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
    AssistantExternalSourceFetchInput,
    AssistantExternalSourceSearchInput,
    AssistantRetrieveProjectContextInput,
    AssistantStatementSearchInput,
    AssistantToolInput,
    PDF_CHAT_TOOL_INPUT_TYPES,
    PositiveStrictInt,
    EXTERNAL_SOURCE_SEARCH_MAX_RESULTS_PER_SOURCE,
    ExternalSourceReadLimit,
    ExternalSourceSearchSourceName,
    ExternalSourceSearchLimit,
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
from app.chat.agent.external_source_authorization import (
    authorize_local_search_sources,
    require_arxiv_authorized,
)
from app.chat.context.read_file_limits import DEFAULT_READ_FILE_LIMIT
from app.chat.agent.tool.document_target import (
    resolve_read_file_document_id,
    resolve_retrieval_document_id,
    resolve_statement_search_document_id,
)
from app.chat.agent.tool.project_documents import list_project_documents_impl
from app.chat.agent.tool.read_file import (
    DOCUMENT_TEXT_UNAVAILABLE_MESSAGE,
    DocumentTextUnavailableError,
    read_file_with_sources_impl,
)
from app.chat.agent.tool.external_sources import (
    external_source_fetch_impl,
    external_source_search_impl,
)
from app.external_sources.read_limits import EXTERNAL_SOURCE_READ_DEFAULT_LIMIT
from app.external_sources.errors import (
    ExternalSourceHandleError,
    ExternalSourceNotFoundError,
    ExternalSourceUnavailableError,
)
from app.external_sources.service import ExternalSourceDiagnosticContext
from app.chat.agent.tool.retrieval import retrieve_project_context_impl
from app.chat.agent.tool.statement_search import statement_search_impl
from app.chat.agent.tool.runtime import PdfChatToolRuntime
from app.chat.agent.tool.types import (
    ProjectDocumentsToolResult,
    ReadFileResult,
    ReadFileSourceArtifact,
    RetrievalSourceArtifact,
    ExternalSourceToolArtifact,
)
from app.chat.context.types import PdfChatModelCallContext
from app.core.config import Settings
from app.rag.embeddings import EmbeddingRuntime
from app.statement_index.types import StatementSearchSourceArtifact


EXTERNAL_SOURCE_REFERENCE_ERROR_MESSAGE = (
    "The external-source reference or line offset is invalid or stale. Rerun "
    "external_source_search, then pass its returned source, article, and offset "
    "unchanged."
)
EXTERNAL_SOURCE_SEARCH_VALIDATION_ERROR_MESSAGE = (
    "The external-source search arguments are invalid. Use a non-empty query and "
    "only enabled sources, then retry external_source_search."
)
EXTERNAL_SOURCE_UNAVAILABLE_ERROR_MESSAGE = (
    "This external source is temporarily unavailable. Retry external_source_search "
    "later, or answer with a source-unavailable caveat; never guess an article key."
)


class _ListProjectDocumentsRuntimeInput(AssistantNoToolInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _RetrieveProjectContextRuntimeInput(AssistantRetrieveProjectContextInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _StatementSearchRuntimeInput(AssistantStatementSearchInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _ReadFileRuntimeInput(AssistantReadFileInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _ExternalSourceSearchRuntimeInput(AssistantExternalSourceSearchInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _ExternalSourceFetchRuntimeInput(AssistantExternalSourceFetchInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _ArxivSearchRuntimeInput(AssistantArxivSearchInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _ArxivReadRuntimeInput(AssistantArxivReadInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


def canonicalize_pdf_chat_tool_input(
    *,
    tool_name: str,
    tool_input: dict[str, Any],
) -> AssistantToolInput:
    """Admit provider arguments through the model-bound tool contract."""

    input_schema = PDF_CHAT_TOOL_INPUT_TYPES.get(tool_name)
    if input_schema is None:
        raise ValueError(f"Unsupported PDF chat tool {tool_name!r}.")
    unexpected_fields = sorted(set(tool_input) - set(input_schema.model_fields))
    if unexpected_fields:
        formatted_fields = ", ".join(unexpected_fields)
        raise ValueError(
            f"{tool_name} input has unexpected fields: {formatted_fields}."
        )
    return input_schema.model_validate(tool_input)


def build_pdf_chat_tools(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    embedding_runtime: EmbeddingRuntime,
    arxiv_research_service: ArxivResearchService | None = None,
) -> list[BaseTool]:
    """Build fresh LangChain tools whose docstrings are model instructions."""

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
    ) -> tuple[ReadFileResult, ReadFileSourceArtifact]:
        """Read document text lines for a project PDF using 1-indexed pagination."""
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        resolved_document_id = resolve_read_file_document_id(
            tool_runtime.context,
            document_id,
        )
        try:
            return await read_file_with_sources_impl(
                session_factory=tool_runtime.session_factory,
                project_id=tool_runtime.project_id,
                document_id=resolved_document_id,
                offset=offset,
                limit=limit,
                source_registry=tool_runtime.read_file_sources,
            )
        except DocumentTextUnavailableError as exc:
            raise ToolException(DOCUMENT_TEXT_UNAVAILABLE_MESSAGE) from exc

    @tool(
        args_schema=_ExternalSourceSearchRuntimeInput,
        response_format="content_and_artifact",
    )
    async def external_source_search(
        query: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        sources: tuple[ExternalSourceSearchSourceName, ...] = (),
        limit_per_source: ExternalSourceSearchLimit = (
            EXTERNAL_SOURCE_SEARCH_MAX_RESULTS_PER_SOURCE
        ),
    ) -> tuple[str, ExternalSourceToolArtifact]:
        """Search exact passages in the currently enabled local sources.

        Omit sources to search every enabled source, or choose an enabled subset.
        Results are grouped by source and include a reference accepted directly
        by external_source_fetch. An error group says whether a retry is appropriate;
        never invent an article key when a source returns no valid reference.
        Cite nLab and Stacks chunks with their exact source_ref. Never combine,
        alter, infer, or invent source refs, and never cite internal offsets.
        """
        sources = await authorize_local_search_sources(session_factory, sources)
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        model_result, artifact = await external_source_search_impl(
            session_factory=tool_runtime.session_factory,
            query=query,
            sources=sources,
            limit_per_source=limit_per_source,
            settings=settings,
            embedding_runtime=embedding_runtime,
            diagnostic_context=_external_source_diagnostic_context(tool_runtime),
            source_ref_allocator=tool_runtime.external_source_citation_refs,
        )
        return json.dumps(model_result), artifact

    @tool(
        args_schema=_ExternalSourceFetchRuntimeInput,
        response_format="content_and_artifact",
    )
    async def external_source_fetch(
        runtime: ToolRuntime[PdfChatModelCallContext],
        source: ExternalSourceSearchSourceName,
        article: StrictStr,
        offset: PositiveStrictInt = 1,
        limit: ExternalSourceReadLimit = EXTERNAL_SOURCE_READ_DEFAULT_LIMIT,
    ) -> tuple[str, ExternalSourceToolArtifact]:
        """Read numbered Markdown lines from one stored external-source article.

        Pass source, article, and offset unchanged from a search or link reference.
        Use next_offset to continue reading the same article.
        If the reference is rejected, search again; never substitute a title or URL.
        This tool never fetches an arbitrary URL or a project PDF.
        Cite an nLab or Stacks window with its exact source_ref. Never alter or
        invent the ref, and do not print its internal offsets as citation prose.
        """
        await authorize_local_search_sources(session_factory, (source,))
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        try:
            model_result, artifact = await external_source_fetch_impl(
                session_factory=tool_runtime.session_factory,
                source=source,
                article=article,
                offset=offset,
                limit=limit,
                diagnostic_context=_external_source_diagnostic_context(tool_runtime),
                source_ref_allocator=tool_runtime.external_source_citation_refs,
            )
        except (ExternalSourceHandleError, ExternalSourceNotFoundError) as exc:
            raise ToolException(EXTERNAL_SOURCE_REFERENCE_ERROR_MESSAGE) from exc
        except ExternalSourceUnavailableError as exc:
            raise ToolException(EXTERNAL_SOURCE_UNAVAILABLE_ERROR_MESSAGE) from exc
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
    ) -> tuple[str, ExternalSourceToolArtifact]:
        """Search official arXiv metadata with bounded optional filters.

        Results retain arXiv relevance order. Use a returned exact versioned
        arXiv ID with arxiv_read; never pass a URL to the read tool.
        """
        del runtime
        await require_arxiv_authorized(session_factory)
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
    ) -> tuple[str, ExternalSourceToolArtifact]:
        """Read bounded HTML-derived Markdown for one exact versioned arXiv ID.

        Pass only a bare versioned ID from arxiv_search. Use section_id to
        navigate or the opaque cursor to continue; arbitrary URLs are rejected.
        """
        del runtime
        await require_arxiv_authorized(session_factory)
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
    external_source_search.handle_tool_error = True
    external_source_search.handle_validation_error = (
        EXTERNAL_SOURCE_SEARCH_VALIDATION_ERROR_MESSAGE
    )
    external_source_fetch.handle_tool_error = True
    external_source_fetch.handle_validation_error = (
        EXTERNAL_SOURCE_REFERENCE_ERROR_MESSAGE
    )
    read_file.handle_tool_error = True

    return [
        list_project_documents,
        retrieve_project_context,
        statement_search,
        read_file,
        external_source_search,
        external_source_fetch,
        arxiv_search,
        arxiv_read,
    ]


def _external_source_diagnostic_context(
    runtime: PdfChatToolRuntime,
) -> ExternalSourceDiagnosticContext:
    context = runtime.context
    return ExternalSourceDiagnosticContext(
        request_id=context.get("correlationRequestId"),
        project_id=context.get("project_id"),
        thread_id=context.get("correlationThreadId"),
        turn_id=context.get("correlationChatTurnId"),
        tool_call_id=runtime.tool_call_id,
    )
