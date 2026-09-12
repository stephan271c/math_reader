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
    AssistantSearchArxivInput,
    AssistantSearchExternalSourcesInput,
    AssistantSearchProjectInput,
    AssistantSearchStatementsInput,
    AssistantToolInput,
    PDF_CHAT_TOOL_INPUT_TYPES,
    ExternalSourceSearchSourceName,
    RetrievalTarget,
)
from app.arxiv.research import ArxivResearchService
from app.chat.agent.tool.arxiv import (
    search_arxiv_impl,
    arxiv_tool_error_message,
)
from app.arxiv.research import ArxivResearchServiceError
from app.chat.agent.external_source_authorization import (
    authorize_local_search_sources,
    local_external_source_tool_description,
    require_arxiv_authorized,
)
from app.chat.agent.tool.document_target import (
    resolve_retrieval_document_id,
)
from app.chat.agent.tool.errors import ModelToolInputError, ModelToolUnavailableError
from app.chat.agent.tool.external_sources import (
    search_external_sources_impl,
)
from app.external_sources.service import ExternalSourceDiagnosticContext
from app.chat.agent.tool.search_project import search_project_impl
from app.chat.agent.tool.search_statements import search_statements_impl
from app.chat.agent.tool.runtime import PdfChatToolRuntime
from app.chat.agent.tool.types import (
    RetrievalSourceArtifact,
    ExternalSourceToolArtifact,
)
from app.chat.context.types import PdfChatModelCallContext
from app.chat.project_external_files import known_external_files
from app.core.config import Settings
from app.rag.embeddings import EmbeddingRuntime
from app.statement_index.types import StatementSearchSourcesArtifact
from doc_processing.arxiv.research import ArxivResearchContractError


class _SearchProjectRuntimeInput(AssistantSearchProjectInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _SearchStatementsRuntimeInput(AssistantSearchStatementsInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _SearchExternalSourcesRuntimeInput(AssistantSearchExternalSourcesInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


class _SearchArxivRuntimeInput(AssistantSearchArxivInput):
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
        args_schema=_SearchProjectRuntimeInput,
        response_format="content_and_artifact",
    )
    async def search_project(
        query: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        scope: RetrievalTarget,
        document_id: StrictStr | None = None,
    ) -> tuple[str, RetrievalSourceArtifact]:
        """Find evidence about a topic with semantic retrieval from project PDFs.

        Expand a hit with read_file using its file_path and zero-based offset.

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
        model_result, artifact = await search_project_impl(
            session_factory=tool_runtime.session_factory,
            settings=settings,
            embedding_runtime=embedding_runtime,
            project_id=tool_runtime.project_id,
            query=query,
            document_id=resolved_document_id,
        )
        return json.dumps(model_result), artifact

    @tool(
        args_schema=_SearchStatementsRuntimeInput,
        response_format="content_and_artifact",
    )
    async def search_statements(
        query: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        document_id: StrictStr,
    ) -> tuple[str, StatementSearchSourcesArtifact]:
        """Find a named statement in an explicit document_id.

        Pass its display name, such as `Theorem 4.5`. Returns up to five ranked,
        separately citeable matches; an empty list means no indexed name matched.
        Use each match's file_path and zero-based offset in read_file to
        expand its context; another valid offset may be chosen. Invalid or
        inaccessible documents return a corrective error.
        """
        tool_runtime = PdfChatToolRuntime.from_langchain(
            runtime,
            session_factory=session_factory,
        )
        model_result, artifact = await search_statements_impl(
            session_factory=tool_runtime.session_factory,
            project_id=tool_runtime.project_id,
            query=query,
            document_id=document_id,
        )
        return json.dumps(model_result), artifact

    @tool(
        args_schema=_SearchExternalSourcesRuntimeInput,
        response_format="content_and_artifact",
        description=local_external_source_tool_description(
            "search_external_sources",
            ("nlab", "stacks", "wikipedia"),
        ),
    )
    async def search_external_sources(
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
        model_result, artifact = await search_external_sources_impl(
            session_factory=tool_runtime.session_factory,
            query=query,
            sources=sources,
            settings=settings,
            embedding_runtime=embedding_runtime,
            diagnostic_context=_external_source_diagnostic_context(tool_runtime),
            source_ref_allocator=tool_runtime.external_source_citation_refs,
        )
        registry = known_external_files(runtime.context)
        for group in model_result["sources"]:
            for item in group["results"]:
                registry.remember(item["source"], item["reference"], item["title"])
                for linked in item["linked_articles"]:
                    registry.remember(
                        linked["source"], linked["reference"], linked["title"]
                    )
        return json.dumps(model_result), artifact

    @tool(args_schema=_SearchArxivRuntimeInput, response_format="content_and_artifact")
    async def search_arxiv(
        query: StrictStr,
        runtime: ToolRuntime[PdfChatModelCallContext],
        authors: tuple[StrictStr, ...] = (),
        categories: tuple[StrictStr, ...] = (),
        submitted_from: date | None = None,
        submitted_until: date | None = None,
    ) -> tuple[str, ExternalSourceToolArtifact]:
        """Discover papers using official arXiv bibliographic metadata.

        Pass a non-empty query. Optional authors/categories accept up to eight values;
        submitted date bounds are inclusive. Returns up to five papers or an empty
        list. Pass returned file_path to read_file; it resolves the latest
        available version even when the reference includes a version suffix. Invalid filters or
        unavailable search return a corrective error.
        """
        await require_arxiv_authorized(session_factory)
        if arxiv_research_service is None:
            raise RuntimeError("arXiv research service is unavailable")
        try:
            content, artifact = await search_arxiv_impl(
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
        registry = known_external_files(runtime.context)
        for item in content["results"]:
            registry.remember(item["source"], item["reference"], item["title"])
        return json.dumps(content), artifact

    return [
        search_project,
        search_statements,
        search_external_sources,
        search_arxiv,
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
