"""Runtime contract shared by all PDF chat tools."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from langchain.tools import ToolRuntime
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.types import PdfChatModelCallContext
from app.external_sources.citations import ExternalSourceCitationRefAllocator
from app.chat.agent.tool.read_file_source import ReadFileSourceRegistry


@dataclass(frozen=True, slots=True)
class PdfChatToolRuntime:
    """Validated LangChain runtime values needed by project-scoped tools."""

    context: PdfChatModelCallContext
    project_id: UUID
    session_factory: async_sessionmaker[AsyncSession]
    tool_call_id: str | None
    external_source_citation_refs: ExternalSourceCitationRefAllocator
    read_file_sources: ReadFileSourceRegistry

    @classmethod
    def from_langchain(
        cls,
        runtime: ToolRuntime[PdfChatModelCallContext],
        *,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> PdfChatToolRuntime:
        """Validate chat context and preserve tool_call_id for artifacts."""

        context = runtime.context
        if context is None:
            raise ValueError("PDF chat tools require runtime context.")
        external_source_citation_refs = context.get("externalSourceCitationRefs")
        if external_source_citation_refs is None:
            raise RuntimeError(
                "PDF chat tools require response-scoped external-source citation refs."
            )
        if not isinstance(
            external_source_citation_refs, ExternalSourceCitationRefAllocator
        ):
            raise TypeError(
                "PDF chat external-source citation refs have an invalid type."
            )
        read_file_sources = context.get("readFileSources")
        if read_file_sources is None:
            raise RuntimeError(
                "PDF chat tools require a response-scoped read-file source registry."
            )
        if not isinstance(read_file_sources, ReadFileSourceRegistry):
            raise TypeError("PDF chat read-file source registry has an invalid type.")
        return cls(
            context=context,
            project_id=UUID(context["project_id"]),
            session_factory=session_factory,
            tool_call_id=runtime.tool_call_id,
            external_source_citation_refs=external_source_citation_refs,
            read_file_sources=read_file_sources,
        )
