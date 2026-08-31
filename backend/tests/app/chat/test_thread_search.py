from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from sqlalchemy.dialects import postgresql

import app.db.models  # noqa: F401 - registers cross-module ORM relationships
from app.chat.enums import ChatMessageRole
from app.chat.message_parts import (
    MESSAGE_PARTS_SCHEMA_VERSION,
    MessagePartsDocumentV2,
    StoredReasoningPart,
    StoredTextPart,
    human_message_parts,
    message_parts_to_storage,
)
from app.chat.repository import (
    ChatRepository,
    RankedThreadSearchRow,
    _build_ranked_thread_search_statement,
)
from app.chat.search_projection import CHAT_MESSAGE_SEARCH_TEXT_BM25_INDEX_NAME
from app.chat.search import (
    CHAT_THREAD_SEARCH_MAX_CANDIDATES,
    ChatThreadSearchService,
    expanded_candidate_limit,
    initial_candidate_limit,
    original_text_excerpt,
)


def _ranked_row(
    *,
    thread_id: UUID,
    message_id: UUID,
    candidate_count: int,
    text: str,
) -> RankedThreadSearchRow:
    return RankedThreadSearchRow(
        thread_id=thread_id,
        project_id=uuid4(),
        project_name="Project",
        title="Thread",
        updated_at=datetime(2026, 1, 1, tzinfo=UTC),
        message_id=message_id,
        message_role=ChatMessageRole.human,
        message_index=3,
        parts_json=message_parts_to_storage(
            human_message_parts(message_id=message_id, text=text)
        ),
        candidate_count=candidate_count,
    )


def test_candidate_limits_expand_but_remain_hard_bounded() -> None:
    assert initial_candidate_limit(1) == 50
    assert initial_candidate_limit(25) == 125
    assert expanded_candidate_limit(50) == 100
    assert expanded_candidate_limit(400) == CHAT_THREAD_SEARCH_MAX_CANDIDATES
    assert expanded_candidate_limit(CHAT_THREAD_SEARCH_MAX_CANDIDATES) == 500


@pytest.mark.parametrize("project_id", [None, uuid4()])
def test_ranked_statement_preserves_bm25_top_k_before_thread_collapse(
    project_id: UUID | None,
) -> None:
    statement = _build_ranked_thread_search_statement(
        normalized_query="alpha beta",
        project_id=project_id,
        candidate_limit=50,
        result_limit=10,
    )
    rendered = str(
        statement.compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": True},
        )
    )

    assert "chat_message_search_candidates AS MATERIALIZED" in rendered
    assert (
        "chat_messages.search_text <@> to_bm25query("
        f"'alpha beta', '{CHAT_MESSAGE_SEARCH_TEXT_BM25_INDEX_NAME}')"
    ) in rendered
    assert "ORDER BY (chat_messages.search_text <@>" in rendered
    assert "chat_messages.id ASC" in rendered
    assert "LIMIT 50" in rendered
    assert "chat_message_search_candidates.score < 0.0" in rendered
    assert "PARTITION BY genuine_chat_message_search_candidates.thread_id" in rendered
    assert "chat_threads.updated_at DESC" in rendered
    if project_id is None:
        assert "chat_threads.project_id =" not in rendered
    else:
        assert f"chat_threads.project_id = '{project_id}'" in rendered


def test_excerpt_is_literal_canonical_text_and_omits_reasoning() -> None:
    message_id = uuid4()
    original = r"**Proof.** Since $\alpha \leq \beta$, the claim follows."
    storage = message_parts_to_storage(
        MessagePartsDocumentV2(
            schema_version=MESSAGE_PARTS_SCHEMA_VERSION,
            parts=(
                StoredReasoningPart(
                    id=f"part-{message_id}-0",
                    type="reasoning",
                    text="private chain of thought",
                    state="completed",
                ),
                StoredTextPart(
                    id=f"part-{message_id}-1",
                    type="text",
                    text=original,
                    state="completed",
                ),
            ),
        )
    )

    excerpt = original_text_excerpt(parts_json=storage, message_id=message_id)

    assert excerpt == original
    assert "private" not in excerpt
    assert "schema_version" not in excerpt


async def test_service_expands_concentrated_candidates_until_distinct_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_message_id = uuid4()
    second_message_id = uuid4()
    calls: list[int] = []

    async def search_ranked_threads(
        _repository: ChatRepository,
        *,
        normalized_query: str,
        project_id: UUID | None,
        candidate_limit: int,
        result_limit: int,
    ) -> list[RankedThreadSearchRow]:
        assert normalized_query == "alpha"
        assert project_id is None
        assert result_limit == 2
        calls.append(candidate_limit)
        first = _ranked_row(
            thread_id=uuid4(),
            message_id=first_message_id,
            candidate_count=candidate_limit,
            text="first alpha",
        )
        if len(calls) == 1:
            return [first]
        return [
            first,
            _ranked_row(
                thread_id=uuid4(),
                message_id=second_message_id,
                candidate_count=candidate_limit,
                text="second alpha",
            ),
        ]

    monkeypatch.setattr(
        ChatRepository,
        "search_ranked_threads",
        search_ranked_threads,
    )
    results = await ChatThreadSearchService(object()).search(  # type: ignore[arg-type]
        query=r"\alpha",
        project_id=None,
        limit=2,
    )

    assert calls == [50, 100]
    assert [result.winning_message_id for result in results] == [
        first_message_id,
        second_message_id,
    ]


async def test_operator_only_query_returns_no_matches_without_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_ranked(*args: object, **kwargs: object) -> None:
        pytest.fail("normalized-empty recent mode executed BM25")

    async def fail_recent(*args: object, **kwargs: object) -> None:
        pytest.fail("operator-only input entered recent mode")

    monkeypatch.setattr(ChatRepository, "search_ranked_threads", fail_ranked)
    monkeypatch.setattr(ChatRepository, "list_recent_threads_for_search", fail_recent)

    assert (
        await ChatThreadSearchService(object()).search(  # type: ignore[arg-type]
            query=' " OR -- ',
            project_id=None,
            limit=10,
        )
        == []
    )


async def test_whitespace_query_uses_recent_mode_without_ranked_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recent_calls: list[int] = []

    async def fail_ranked(*args: object, **kwargs: object) -> None:
        pytest.fail("blank input executed BM25")

    async def no_recent(
        _repository: ChatRepository,
        *,
        project_id: UUID | None,
        limit: int,
    ) -> list[object]:
        assert project_id is None
        recent_calls.append(limit)
        return []

    monkeypatch.setattr(ChatRepository, "search_ranked_threads", fail_ranked)
    monkeypatch.setattr(ChatRepository, "list_recent_threads_for_search", no_recent)

    assert (
        await ChatThreadSearchService(object()).search(  # type: ignore[arg-type]
            query=" \t\n ",
            project_id=None,
            limit=10,
        )
        == []
    )
    assert recent_calls == [10]
