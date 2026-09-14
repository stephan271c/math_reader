from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from sqlalchemy.dialects import postgresql

import app.db.models  # noqa: F401 - registers cross-module ORM relationships
from app.chat.enums import ChatMessageRole
from app.chat.message_parts import (
    MESSAGE_PARTS_SCHEMA_VERSION,
    MessagePartsDocumentV1,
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
from app.chat.search import ChatThreadSearchService, original_text_excerpt
from app.chat.search_query import (
    ChatSearchPrefixQuery,
    compile_chat_search_prefix_query,
    normalize_chat_search_terms,
)


def _ranked_row(
    *,
    thread_id: UUID,
    message_id: UUID,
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
    )


@pytest.mark.parametrize(
    ("normalized_query", "expected"),
    [
        ("alpha beta", ChatSearchPrefixQuery("alpha:* | beta:*")),
        ("tensor_map_v2 45", ChatSearchPrefixQuery("tensor_map_v2:* | 45:*")),
        ("", None),
        ("   ", None),
    ],
)
def test_prefix_query_compiler_accepts_only_normalized_lexical_terms(
    normalized_query: str,
    expected: ChatSearchPrefixQuery | None,
) -> None:
    assert compile_chat_search_prefix_query(normalized_query) == expected


@pytest.mark.parametrize(
    "normalized_query",
    ["alpha | beta", "alpha:*", "(alpha)", "alpha & beta", "alpha\\beta"],
)
def test_prefix_query_compiler_rejects_tsquery_syntax(
    normalized_query: str,
) -> None:
    with pytest.raises(ValueError, match="normalized lexical alphabet"):
        compile_chat_search_prefix_query(normalized_query)


def test_prefix_query_value_rejects_uncompiled_input() -> None:
    with pytest.raises(ValueError, match="validated terms only"):
        ChatSearchPrefixQuery("alpha:* | beta & gamma:*")


@pytest.mark.parametrize(
    ("raw_query", "expected"),
    [
        ('"alpha" OR beta:* & gamma\\delta', "alpha beta gamma delta"),
        ("α OR \\beta", "alpha beta"),
        ("OR --", ""),
    ],
)
def test_chat_query_normalization_removes_operator_structure(
    raw_query: str,
    expected: str,
) -> None:
    assert normalize_chat_search_terms(raw_query) == expected


@pytest.mark.parametrize("project_id", [None, uuid4()])
def test_ranked_statement_uses_bound_prefix_fts_before_thread_collapse(
    project_id: UUID | None,
) -> None:
    statement = _build_ranked_thread_search_statement(
        prefix_query=ChatSearchPrefixQuery("alpha:* | beta:*"),
        project_id=project_id,
        result_limit=10,
    )
    rendered = str(
        statement.compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": True},
        )
    )

    assert "matching_chat_messages AS" in rendered
    assert "to_tsvector('simple'::regconfig, chat_messages.search_text)" in rendered
    assert "@@ to_tsquery('simple'::regconfig, 'alpha:* | beta:*')" in rendered
    assert "ts_rank_cd(" in rendered
    assert "PARTITION BY matching_chat_messages.thread_id" in rendered
    assert "matching_chat_messages.rank DESC" in rendered
    assert "matching_chat_messages.message_id ASC" in rendered
    assert "ranked_chat_messages.rank DESC" in rendered
    assert "chat_threads.updated_at DESC" in rendered
    matching_sql, ranked_and_final_sql = rendered.split(
        "ranked_chat_messages AS",
        maxsplit=1,
    )
    ranked_sql, final_sql = ranked_and_final_sql.split(
        "SELECT ranked_chat_messages.thread_id",
        maxsplit=1,
    )
    assert "chat_messages.role" not in matching_sql
    assert "chat_messages.canonical_index" not in matching_sql
    assert "chat_messages.parts_json" not in matching_sql
    assert "parts_json" not in ranked_sql
    assert "JOIN chat_messages ON chat_messages.id" in final_sql
    assert "chat_messages.role AS message_role" in final_sql
    assert "chat_messages.canonical_index AS message_index" in final_sql
    assert "chat_messages.parts_json" in final_sql
    if project_id is None:
        assert "JOIN chat_threads" not in matching_sql
        assert "chat_threads.project_id =" not in rendered
    else:
        assert "JOIN chat_threads" in matching_sql
        assert f"chat_threads.project_id = '{project_id}'" in matching_sql


def test_excerpt_is_literal_canonical_text_and_omits_reasoning() -> None:
    message_id = uuid4()
    original = r"**Proof.** Since $\alpha \leq \beta$, the claim follows."
    storage = message_parts_to_storage(
        MessagePartsDocumentV1(
            schema_version=MESSAGE_PARTS_SCHEMA_VERSION,
            parts=(
                StoredReasoningPart(
                    id=f"part-{message_id}-0",
                    type="reasoning",
                    text="private chain of thought",
                    state="completed",
                    duration_ms=100,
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


async def test_service_executes_one_ranked_search_for_non_empty_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_message_id = uuid4()
    second_message_id = uuid4()
    calls: list[ChatSearchPrefixQuery] = []

    async def search_ranked_threads(
        _repository: ChatRepository,
        *,
        prefix_query: ChatSearchPrefixQuery,
        project_id: UUID | None,
        result_limit: int,
    ) -> list[RankedThreadSearchRow]:
        assert project_id is None
        assert result_limit == 2
        calls.append(prefix_query)
        return [
            _ranked_row(
                thread_id=uuid4(),
                message_id=first_message_id,
                text="first alpha",
            ),
            _ranked_row(
                thread_id=uuid4(),
                message_id=second_message_id,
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

    assert calls == [ChatSearchPrefixQuery("alpha:*")]
    assert [result.winning_message_id for result in results] == [
        first_message_id,
        second_message_id,
    ]


async def test_operator_only_query_returns_no_matches_without_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_ranked(*args: object, **kwargs: object) -> None:
        pytest.fail("normalized-empty recent mode executed FTS")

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
        pytest.fail("blank input executed FTS")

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
