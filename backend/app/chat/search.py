"""Application service for bounded global and project thread search."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.enums import ChatMessageRole
from app.chat.message_parts import StoredTextPart, message_parts_from_storage
from app.chat.repository import ChatRepository, RankedThreadSearchRow
from app.projects.exceptions import ProjectNotFoundError
from app.projects.repository import ProjectsRepository
from doc_processing.retrieval.search_normalization import normalize_bm25_query

CHAT_THREAD_SEARCH_DEFAULT_LIMIT = 10
CHAT_THREAD_SEARCH_MAX_LIMIT = 25
CHAT_THREAD_SEARCH_QUERY_MAX_CHARS = 500
CHAT_THREAD_SEARCH_EXCERPT_MAX_CHARS = 240
# A ten-result command modal normally scans five message hits per desired thread.
# Expansion handles concentrated hits, while the cap keeps every request bounded.
CHAT_THREAD_SEARCH_CANDIDATE_MULTIPLIER = 5
CHAT_THREAD_SEARCH_MIN_CANDIDATES = 50
CHAT_THREAD_SEARCH_MAX_CANDIDATES = 500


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


def initial_candidate_limit(result_limit: int) -> int:
    """Return the first independently bounded message candidate count."""

    return min(
        CHAT_THREAD_SEARCH_MAX_CANDIDATES,
        max(
            CHAT_THREAD_SEARCH_MIN_CANDIDATES,
            result_limit * CHAT_THREAD_SEARCH_CANDIDATE_MULTIPLIER,
        ),
    )


def expanded_candidate_limit(current_limit: int) -> int:
    """Geometrically expand a candidate scan without exceeding its hard cap."""

    return min(CHAT_THREAD_SEARCH_MAX_CANDIDATES, current_limit * 2)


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
    """Authorize scope, select recent/ranked mode, and expand ranked candidates."""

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

        normalized_query = normalize_bm25_query(query)
        if not normalized_query:
            return []

        candidate_limit = initial_candidate_limit(limit)
        while True:
            rows = await self._repository.search_ranked_threads(
                normalized_query=normalized_query,
                project_id=project_id,
                candidate_limit=candidate_limit,
                result_limit=limit,
            )
            if len(rows) >= limit:
                return [_ranked_result(row) for row in rows]
            genuine_candidate_count = rows[0].candidate_count if rows else 0
            if (
                genuine_candidate_count < candidate_limit
                or candidate_limit >= CHAT_THREAD_SEARCH_MAX_CANDIDATES
            ):
                return [_ranked_result(row) for row in rows]
            candidate_limit = expanded_candidate_limit(candidate_limit)


__all__ = [
    "CHAT_THREAD_SEARCH_CANDIDATE_MULTIPLIER",
    "CHAT_THREAD_SEARCH_DEFAULT_LIMIT",
    "CHAT_THREAD_SEARCH_EXCERPT_MAX_CHARS",
    "CHAT_THREAD_SEARCH_MAX_CANDIDATES",
    "CHAT_THREAD_SEARCH_MAX_LIMIT",
    "CHAT_THREAD_SEARCH_MIN_CANDIDATES",
    "CHAT_THREAD_SEARCH_QUERY_MAX_CHARS",
    "ChatThreadSearchResult",
    "ChatThreadSearchService",
    "expanded_candidate_limit",
    "initial_candidate_limit",
    "original_text_excerpt",
]
