from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from langchain.tools import ToolRuntime
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.project_scope import ProjectScope, project_scope_from_context
from app.chat.agent.tool.document_target import (
    RetrievalTarget,
    resolve_read_file_document_id,
    resolve_retrieval_document_id,
    resolve_statement_search_document_id,
)
from app.chat.context.types import PdfChatModelCallContext


@dataclass(frozen=True, slots=True)
class PdfChatToolRuntime:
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
        context = runtime.context
        if context is None:
            raise ValueError("PDF chat tools require runtime context.")
        return cls(
            context=context,
            scope=project_scope_from_context(context),
            session_factory=session_factory_provider(),
            tool_call_id=runtime.tool_call_id,
        )

    def retrieval_document_id(
        self,
        *,
        target: RetrievalTarget | None,
        document_id: str | None,
    ) -> str | None:
        return resolve_retrieval_document_id(self.context, target, document_id)

    def statement_search_document_id(self, document_id: str | None) -> str:
        return resolve_statement_search_document_id(self.context, document_id)

    def read_file_document_id(self, document_id: str | None) -> str:
        return resolve_read_file_document_id(self.context, document_id)
