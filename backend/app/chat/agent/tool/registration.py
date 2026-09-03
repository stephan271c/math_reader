"""Register PDF chat tools and their model-facing instructions."""

from __future__ import annotations

from datetime import date
import json
from typing import Any

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool
from pydantic import ConfigDict, StrictStr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.assistant_payloads import (
    ArxivReadLimit,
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
    ExternalSourceSearchSourceName,
    RetrievalTarget,
)
from app.arxiv.research import ArxivResearchService
from app.chat.agent.tool.arxiv import (
    arxiv_read_impl,
    arxiv_search_impl,
    arxiv_tool_error_message,
)
from app.arxiv.research import ArxivResearchServiceError
from app.chat.agent.external_source_authorization import (
    authorize_local_search_sources,
    local_external_source_tool_description,
    require_arxiv_authorized,
)
from app.chat.context.read_file_limits import DEFAULT_READ_FILE_LIMIT
from app.chat.agent.tool.document_target import (
    resolve_retrieval_document_id,
)
from app.chat.agent.tool.errors import ModelToolInputError, ModelToolUnavailableError
from app.chat.agent.tool.project_documents import list_project_documents_impl
from app.chat.agent.tool.read_file import (
    read_file_with_sources_impl,
)
from app.chat.agent.tool.external_sources import (
    external_source_fetch_impl,
    external_source_search_impl,
)
from app.external_sources.errors import (
    ExternalSourceHandleError,
    ExternalSourceNotFoundError,
    ExternalSourceUnavailableError,
)
from app.external_sources.read_refs import ExternalSourceReadRefCodec
from app.external_sources.service import ExternalSourceDiagnosticContext
from app.chat.agent.tool.retrieval import retrieve_project_context_impl
from app.chat.agent.tool.statement_search import statement_search_impl
from app.chat.agent.tool.runtime import PdfChatToolRuntime
from app.chat.agent.tool.types import (
    ProjectDocumentsSourceArtifact,
    ReadFileResult,
    ReadFileSourceArtifact,
    RetrievalSourceArtifact,
    ExternalSourceToolArtifact,
)
from app.chat.context.types import PdfChatModelCallContext
from app.core.config import Settings
from app.line_window import DEFAULT_LINE_WINDOW_LIMIT
from app.rag.embeddings import EmbeddingRuntime
from app.statement_index.types import StatementSearchSourcesArtifact
from doc_processing.arxiv.research import ArxivResearchContractError


EXTERNAL_SOURCE_REFERENCE_ERROR_MESSAGE = (
    "The external-source read_ref is invalid, expired, or stale. Rerun "
    "external_source_search, then pass one returned read_ref unchanged."
)
EXTERNAL_SOURCE_UNAVAILABLE_ERROR_MESSAGE = (
    "This external source is temporarily unavailable. Retry external_source_search "
    "later, or answer with a source-unavailable caveat; never guess a read_ref."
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

    @tool(
        args_schema=_ListProjectDocumentsRuntimeInput,
        response_format="content_and_artifact",
    )
    async def list_project_documents(
        runtime: ToolRuntime[PdfChatModelCallContext],
    ) -> tuple[str, ProjectDocumentsSourceArtifact]:
        """List up to 500 project PDFs; this tool has no arguments.

        `truncated` means more exist; an empty list means the project has none. Use a
        returned id wherever a document_id is required.
        """
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        model_result, artifact = await list_project_documents_impl(
            session_factory=tool_runtime.session_factory,
            project_id=tool_runtime.project_id,
        )
        return json.dumps(model_result), artifact

    @tool(
        args_schema=_RetrieveProjectContextRuntimeInput,
        response_format="content_and_artifact",
    )
    async def retrieve_project_context(
        query: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        scope: RetrievalTarget,
        document_id: StrictStr | None = None,
    ) -> tuple[str, RetrievalSourceArtifact]:
        """Retrieve evidence chunks from project PDFs.

        `scope` is required: `project` searches searchable PDFs and ignores
        document_id; `document` requires it. Empty output means no match; unavailable
        means the scope has no searchable PDF. Preserve the user's intent and concrete
        entities in a concise and retrieval-focused query; do not include Markdown,
        prose, or explanations.
        """
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        resolved_document_id = resolve_retrieval_document_id(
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
        )
        return json.dumps(model_result), artifact

    @tool(
        args_schema=_StatementSearchRuntimeInput,
        response_format="content_and_artifact",
    )
    async def statement_search(
        query: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        document_id: StrictStr,
    ) -> tuple[str, StatementSearchSourcesArtifact]:
        """Find a named statement in an explicit document_id.

        Pass its display name, such as `Theorem 4.5`. Returns up to five ranked,
        separately citeable matches; an empty list means no indexed name matched.
        Invalid or inaccessible documents return a corrective error.
        """
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        model_result, artifact = await statement_search_impl(
            session_factory=tool_runtime.session_factory,
            project_id=tool_runtime.project_id,
            query=query,
            document_id=document_id,
        )
        return json.dumps(model_result), artifact

    @tool(args_schema=_ReadFileRuntimeInput, response_format="content_and_artifact")
    async def read_file(
        runtime: ToolRuntime[PdfChatModelCallContext],
        document_id: StrictStr,
        offset: PositiveStrictInt = 1,
        limit: PositiveStrictInt = DEFAULT_READ_FILE_LIMIT,
    ) -> tuple[ReadFileResult, ReadFileSourceArtifact]:
        """Read numbered lines from an explicit document_id.

        `offset` is 1-indexed (default 1); `limit` defaults to 200, maximum 2000.
        Continue by passing `next_offset` as offset; null means end of file. Invalid
        ranges or unavailable text return a corrective error.
        """
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        return await read_file_with_sources_impl(
            session_factory=tool_runtime.session_factory,
            project_id=tool_runtime.project_id,
            document_id=document_id,
            offset=offset,
            limit=limit,
            source_registry=tool_runtime.read_file_sources,
        )

    @tool(
        args_schema=_ExternalSourceSearchRuntimeInput,
        response_format="content_and_artifact",
        description=local_external_source_tool_description(
            "external_source_search",
            ("nlab", "stacks", "wikipedia"),
        ),
    )
    async def external_source_search(
        query: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        sources: tuple[ExternalSourceSearchSourceName, ...] = (),
    ) -> tuple[str, ExternalSourceToolArtifact]:
        """Execute the authorized external-source search contract."""
        sources = await authorize_local_search_sources(session_factory, sources)
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        model_result, artifact = await external_source_search_impl(
            session_factory=tool_runtime.session_factory,
            query=query,
            sources=sources,
            settings=settings,
            embedding_runtime=embedding_runtime,
            diagnostic_context=_external_source_diagnostic_context(tool_runtime),
            source_ref_allocator=tool_runtime.external_source_citation_refs,
        )
        return json.dumps(model_result), artifact

    @tool(
        args_schema=_ExternalSourceFetchRuntimeInput,
        response_format="content_and_artifact",
        description=local_external_source_tool_description(
            "external_source_fetch",
            ("nlab", "stacks", "wikipedia"),
        ),
    )
    async def external_source_fetch(
        runtime: ToolRuntime[PdfChatModelCallContext],
        read_ref: StrictStr,
    ) -> tuple[str, ExternalSourceToolArtifact]:
        """Execute the authorized external-source read contract."""
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        try:
            reference = ExternalSourceReadRefCodec(
                settings.llm_secret_encryption_key
            ).open(read_ref)
            await authorize_local_search_sources(session_factory, (reference.source,))
            model_result, artifact = await external_source_fetch_impl(
                session_factory=tool_runtime.session_factory,
                read_ref=read_ref,
                settings=settings,
                diagnostic_context=_external_source_diagnostic_context(tool_runtime),
                source_ref_allocator=tool_runtime.external_source_citation_refs,
            )
        except (ExternalSourceHandleError, ExternalSourceNotFoundError) as exc:
            raise ModelToolInputError(EXTERNAL_SOURCE_REFERENCE_ERROR_MESSAGE) from exc
        except ExternalSourceUnavailableError as exc:
            raise ModelToolUnavailableError(
                EXTERNAL_SOURCE_UNAVAILABLE_ERROR_MESSAGE
            ) from exc
        return json.dumps(model_result), artifact

    @tool(args_schema=_ArxivSearchRuntimeInput, response_format="content_and_artifact")
    async def arxiv_search(
        query: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        authors: tuple[StrictStr, ...] = (),
        categories: tuple[StrictStr, ...] = (),
        submitted_from: date | None = None,
        submitted_until: date | None = None,
    ) -> tuple[str, ExternalSourceToolArtifact]:
        """Search official arXiv metadata for exact paper versions.

        Pass a non-empty query. Optional authors/categories accept up to eight values;
        submitted date bounds are inclusive. Returns up to five papers or an empty
        list. Pass a returned versioned_arxiv_id to arxiv_read. Invalid filters or
        unavailable search return a corrective error.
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
            )
        except ArxivResearchContractError as exc:
            raise ModelToolInputError(arxiv_tool_error_message(exc)) from exc
        except ArxivResearchServiceError as exc:
            raise ModelToolUnavailableError(arxiv_tool_error_message(exc)) from exc
        return json.dumps(content), artifact

    @tool(args_schema=_ArxivReadRuntimeInput, response_format="content_and_artifact")
    async def arxiv_read(
        versioned_arxiv_id: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        offset: PositiveStrictInt = 1,
        limit: ArxivReadLimit = DEFAULT_LINE_WINDOW_LIMIT,
    ) -> tuple[str, ExternalSourceToolArtifact]:
        """Read numbered Markdown from one exact arXiv version.

        Pass a bare versioned_arxiv_id, not a URL. `offset` defaults to 1; `limit`
        defaults to 200, maximum 2000. Continue by passing `next_offset` as offset;
        null means end of the stable snapshot. Invalid ranges or unavailable text
        return a corrective error.
        """
        del runtime
        await require_arxiv_authorized(session_factory)
        if arxiv_research_service is None:
            raise RuntimeError("arXiv research service is unavailable")
        try:
            content, artifact = await arxiv_read_impl(
                service=arxiv_research_service,
                versioned_arxiv_id=versioned_arxiv_id,
                offset=offset,
                limit=limit,
            )
        except ArxivResearchContractError as exc:
            raise ModelToolInputError(arxiv_tool_error_message(exc)) from exc
        except ArxivResearchServiceError as exc:
            raise ModelToolUnavailableError(arxiv_tool_error_message(exc)) from exc
        return json.dumps(content), artifact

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
