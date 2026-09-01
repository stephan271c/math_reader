"""Application service for bounded global and project thread search."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.enums import ChatMessageRole
from app.chat.message_parts import StoredTextPart, message_parts_from_storage
from app.chat.repository import ChatRepository, RankedThreadSearchRow
from app.chat.search_query import (
    compile_chat_search_prefix_query,
    normalize_chat_search_terms,
)
from app.projects.exceptions import ProjectNotFoundError
from app.projects.repository import ProjectsRepository

CHAT_THREAD_SEARCH_DEFAULT_LIMIT = 10
CHAT_THREAD_SEARCH_MAX_LIMIT = 25
CHAT_THREAD_SEARCH_QUERY_MAX_CHARS = 500
CHAT_THREAD_SEARCH_EXCERPT_MAX_CHARS = 240


@dataclass(frozen=True, slots=True)
class ChatThreadSearchResult:
    thread_id: UUID
    project_id: UUID
    project_name: str
    title: str
    updated_at: datetime
    winning_message_id: UUID | None
    winning_message_role: ChatMessageRole | None
    winning_message_index: int | None
    excerpt: str | None


def original_text_excerpt(*, parts_json: object, message_id: UUID) -> str:
    """Project a bounded literal prefix from canonical visible text parts only."""

    document = message_parts_from_storage(parts_json, message_id=message_id)
    visible_text = "\n\n".join(
        part.text for part in document.parts if isinstance(part, StoredTextPart)
    )
    return visible_text[:CHAT_THREAD_SEARCH_EXCERPT_MAX_CHARS]


def _ranked_result(row: RankedThreadSearchRow) -> ChatThreadSearchResult:
    return ChatThreadSearchResult(
        thread_id=row.thread_id,
        project_id=row.project_id,
        project_name=row.project_name,
        title=row.title,
        updated_at=row.updated_at,
        winning_message_id=row.message_id,
        winning_message_role=row.message_role,
        winning_message_index=row.message_index,
        excerpt=original_text_excerpt(
            parts_json=row.parts_json,
            message_id=row.message_id,
        ),
    )


class ChatThreadSearchService:
    """Authorize scope and select recent or ranked prefix-search mode."""

    def __init__(self, session: AsyncSession) -> None:
        self._repository = ChatRepository(session)
        self._projects = ProjectsRepository(session)

    async def search(
        self,
        *,
        query: str,
        project_id: UUID | None,
        limit: int,
    ) -> list[ChatThreadSearchResult]:
        if project_id is not None and await self._projects.get(project_id) is None:
            raise ProjectNotFoundError()

        if not query.strip():
            rows = await self._repository.list_recent_threads_for_search(
                project_id=project_id,
                limit=limit,
            )
            return [
                ChatThreadSearchResult(
                    thread_id=row.thread_id,
                    project_id=row.project_id,
                    project_name=row.project_name,
                    title=row.title,
                    updated_at=row.updated_at,
                    winning_message_id=None,
                    winning_message_role=None,
                    winning_message_index=None,
                    excerpt=None,
                )
                for row in rows
            ]

        prefix_query = compile_chat_search_prefix_query(
            normalize_chat_search_terms(query)
        )
        if prefix_query is None:
            return []
        rows = await self._repository.search_ranked_threads(
            prefix_query=prefix_query,
            project_id=project_id,
            result_limit=limit,
        )
        return [_ranked_result(row) for row in rows]


__all__ = [
    "CHAT_THREAD_SEARCH_DEFAULT_LIMIT",
    "CHAT_THREAD_SEARCH_EXCERPT_MAX_CHARS",
    "CHAT_THREAD_SEARCH_MAX_LIMIT",
    "CHAT_THREAD_SEARCH_QUERY_MAX_CHARS",
    "ChatThreadSearchResult",
    "ChatThreadSearchService",
    "original_text_excerpt",
]
