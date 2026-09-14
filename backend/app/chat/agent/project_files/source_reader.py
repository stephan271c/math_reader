"""Existing bounded source readers behind the standard read_file operation."""

from typing import cast

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.arxiv.research import ArxivResearchService, ArxivResearchServiceError
from app.chat.agent.external_source_authorization import (
    authorize_local_search_sources,
    require_arxiv_authorized,
)
from app.chat.agent.tool.arxiv import arxiv_read_impl, arxiv_tool_error_message
from app.chat.agent.tool.errors import ModelToolInputError, ModelToolUnavailableError
from app.chat.agent.tool.external_sources import external_source_read_impl
from app.chat.agent.tool.types import (
    ExternalReadFileToolArtifact,
    ExternalSourceSearchSourceName,
    ReadFileModelContent,
)
from app.chat.context.types import PdfChatModelCallContext
from app.core.config import Settings
from app.external_sources.errors import (
    ExternalSourceInputError,
    ExternalSourceNotFoundError,
    ExternalSourceUnavailableError,
)
from app.external_sources.service import ExternalSourceDiagnosticContext
from doc_processing.arxiv.research import ArxivResearchContractError


async def read_external_file(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    arxiv_research_service: ArxivResearchService | None,
    context: PdfChatModelCallContext,
    source: str,
    reference: str,
    start_line: int,
    limit: int,
) -> tuple[ReadFileModelContent, ExternalReadFileToolArtifact]:
    if source == "arxiv":
        await require_arxiv_authorized(session_factory)
        if arxiv_research_service is None:
            raise ModelToolUnavailableError("arXiv research service is unavailable.")
        try:
            return await arxiv_read_impl(
                service=arxiv_research_service,
                reference=reference,
                start_line=start_line,
                limit=limit,
            )
        except ArxivResearchContractError as exc:
            raise ModelToolInputError(arxiv_tool_error_message(exc)) from exc
        except ArxivResearchServiceError as exc:
            raise ModelToolUnavailableError(arxiv_tool_error_message(exc)) from exc
    local_source = cast(ExternalSourceSearchSourceName, source)
    await authorize_local_search_sources(session_factory, (local_source,))
    try:
        return await external_source_read_impl(
            session_factory=session_factory,
            source=local_source,
            reference=reference,
            start_line=start_line,
            limit=limit,
            settings=settings,
            diagnostic_context=ExternalSourceDiagnosticContext(
                request_id=context.get("correlationRequestId"),
                project_id=context["project_id"],
                thread_id=context.get("correlationThreadId"),
                turn_id=context.get("correlationChatTurnId"),
                tool_call_id=None,
            ),
            source_ref_allocator=context.get("externalSourceCitationRefs"),
        )
    except ExternalSourceInputError as exc:
        raise ModelToolInputError(str(exc)) from exc
    except ExternalSourceNotFoundError as exc:
        raise ModelToolInputError(
            "Source reference was not found. Copy file_path from source discovery."
        ) from exc
    except ExternalSourceUnavailableError as exc:
        raise ModelToolUnavailableError(
            "This external source is temporarily unavailable. Retry later."
        ) from exc
