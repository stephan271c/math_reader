"""Runtime contract shared by all PDF chat tools."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from langchain.tools import ToolRuntime
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.project_scope import ProjectScope, project_scope_from_context
from app.chat.context.types import PdfChatModelCallContext


@dataclass(frozen=True, slots=True)
class PdfChatToolRuntime:
    """Validated LangChain runtime values needed by project-scoped tools."""

    context: PdfChatModelCallContext
    scope: ProjectScope
    session_factory: async_sessionmaker[AsyncSession]
    tool_call_id: str | None

    @classmethod
    def from_langchain(
        cls,
        runtime: ToolRuntime[PdfChatModelCallContext],
        *,
        session_factory_provider: Callable[[], async_sessionmaker[AsyncSession]],
    ) -> PdfChatToolRuntime:
        """Validate chat context and preserve tool_call_id for artifacts."""

        context = runtime.context
        if context is None:
            raise ValueError("PDF chat tools require runtime context.")
        return cls(
            context=context,
            scope=project_scope_from_context(context),
            session_factory=session_factory_provider(),
            tool_call_id=runtime.tool_call_id,
        )
