from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from sqlalchemy import text
from sqlalchemy.dialects import postgresql

from app.chat.enums import ChatMessageRole
from app.chat.message_parts import (
    MESSAGE_PARTS_SCHEMA_VERSION,
    MessagePartsDocumentV1,
    StoredReasoningPart,
    StoredTextPart,
    message_parts_to_storage,
)
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import _build_ranked_thread_search_statement
from app.chat.search import ChatThreadSearchService
from app.chat.search_query import ChatSearchPrefixQuery
from app.chat.search_projection import (
    CHAT_MESSAGE_SEARCH_TEXT_FTS_GIN_INDEX_NAME,
    project_chat_message_search,
)
from app.projects.models import Project


pytestmark = pytest.mark.postgres


def _message(
    *,
    message_id: UUID,
    thread_id: UUID,
    role: ChatMessageRole,
    index: int,
    text: str,
    reasoning: str | None = None,
) -> ChatMessage:
    parts = [
        StoredTextPart(
            id=f"part-{message_id}-text",
            type="text",
            text=text,
            state="completed",
        )
    ]
    if reasoning is not None:
        parts.insert(
            0,
            StoredReasoningPart(
                id=f"part-{message_id}-reasoning",
                type="reasoning",
                text=reasoning,
                state="completed",
                duration_ms=0,
            ),
        )
    document = MessagePartsDocumentV1(
        schema_version=MESSAGE_PARTS_SCHEMA_VERSION,
        parts=tuple(parts),
    )
    return ChatMessage(
        id=message_id,
        thread_id=thread_id,
        role=role,
        parts_json=message_parts_to_storage(document),
        search_text=project_chat_message_search(document).search_text,
        canonical_index=index,
        metadata_json=None,
        turn_id=None,
    )


async def test_postgres_simple_configuration_preserves_normalized_math_vocabulary(
    postgres_session_factory,
) -> None:
    async with postgres_session_factory() as session:
        parsed = (
            (
                await session.execute(
                    text(
                        """
                    SELECT inputs.source, parsed.token, token_types.alias
                    FROM unnest(ARRAY[
                        'x_i', 'tensor_map_v2', 'alpha', 'theorem', 'theorems',
                        'sum', 'le', 'cup', 'subseteq'
                    ]) WITH ORDINALITY AS inputs(source, source_order)
                    CROSS JOIN LATERAL ts_parse('default', inputs.source)
                        WITH ORDINALITY AS parsed(tokid, token, token_order)
                    JOIN ts_token_type('default') AS token_types USING (tokid)
                    WHERE token_types.alias <> 'blank'
                    ORDER BY inputs.source_order, parsed.token_order
                    """
                    )
                )
            )
            .tuples()
            .all()
        )
        simple_vector = await session.scalar(
            text(
                "SELECT to_tsvector('simple', "
                "'x_i tensor_map_v2 alpha theorem theorems sum le cup subseteq the')::text"
            )
        )
        english_vector = await session.scalar(
            text(
                "SELECT to_tsvector('english', "
                "'x_i tensor_map_v2 alpha theorem theorems sum le cup subseteq the')::text"
            )
        )
        debug_rows = (
            (
                await session.execute(
                    text(
                        """
                    SELECT alias, token, dictionaries::text, lexemes::text
                    FROM ts_debug(
                        'simple',
                        'x_i tensor_map_v2 the theorem theorems'
                    )
                    WHERE alias <> 'blank'
                    """
                    )
                )
            )
            .tuples()
            .all()
        )
        query_rows = (
            (
                await session.execute(
                    text(
                        """
                    SELECT input,
                           to_tsquery('simple', input)::text AS simple_query,
                           to_tsquery('english', input)::text AS english_query
                    FROM unnest(ARRAY[
                        'x_i:*', 'tensor_map_v2:*', 'theorem:*',
                        'theorems:*', 'the:*'
                    ]) WITH ORDINALITY AS queries(input, input_order)
                    ORDER BY input_order
                    """
                    )
                )
            )
            .tuples()
            .all()
        )

    # PostgreSQL 18's default parser splits underscores into adjacent tokens.
    # The built-in simple dictionary retains every normalized component,
    # including the formerly-English-stopword `i` and ordinary word `the`.
    assert parsed == [
        ("x_i", "x", "asciiword"),
        ("x_i", "i", "asciiword"),
        ("tensor_map_v2", "tensor", "asciiword"),
        ("tensor_map_v2", "map", "asciiword"),
        ("tensor_map_v2", "v2", "numword"),
        ("alpha", "alpha", "asciiword"),
        ("theorem", "theorem", "asciiword"),
        ("theorems", "theorems", "asciiword"),
        ("sum", "sum", "asciiword"),
        ("le", "le", "asciiword"),
        ("cup", "cup", "asciiword"),
        ("subseteq", "subseteq", "asciiword"),
    ]
    assert simple_vector == (
        "'alpha':6 'cup':11 'i':2 'le':10 'map':4 'subseteq':12 "
        "'sum':9 'tensor':3 'the':13 'theorem':7 'theorems':8 'v2':5 'x':1"
    )
    assert english_vector == (
        "'alpha':6 'cup':11 'le':10 'map':4 'subseteq':12 'sum':9 "
        "'tensor':3 'theorem':7,8 'v2':5 'x':1"
    )
    assert debug_rows == [
        ("asciiword", "x", "{simple}", "{x}"),
        ("asciiword", "i", "{simple}", "{i}"),
        ("asciiword", "tensor", "{simple}", "{tensor}"),
        ("asciiword", "map", "{simple}", "{map}"),
        ("numword", "v2", "{simple}", "{v2}"),
        ("asciiword", "the", "{simple}", "{the}"),
        ("asciiword", "theorem", "{simple}", "{theorem}"),
        ("asciiword", "theorems", "{simple}", "{theorems}"),
    ]
    assert query_rows == [
        ("x_i:*", "'x':* <-> 'i':*", "'x':*"),
        (
            "tensor_map_v2:*",
            "'tensor':* <-> 'map':* <-> 'v2':*",
            "'tensor':* <-> 'map':* <-> 'v2':*",
        ),
        ("theorem:*", "'theorem':*", "'theorem':*"),
        ("theorems:*", "'theorems':*", "'theorem':*"),
        ("the:*", "'the':*", ""),
    ]


async def test_real_prefix_fts_returns_distinct_threads_and_respects_scope(
    postgres_session_factory,
) -> None:
    first_project_id = UUID("51000000-0000-0000-0000-000000000001")
    second_project_id = UUID("51000000-0000-0000-0000-000000000002")
    repeated_thread_id = UUID("52000000-0000-0000-0000-000000000001")
    distinct_thread_id = UUID("52000000-0000-0000-0000-000000000002")
    other_project_thread_id = UUID("52000000-0000-0000-0000-000000000003")
    math_thread_id = UUID("52000000-0000-0000-0000-000000000004")
    private_thread_id = UUID("52000000-0000-0000-0000-000000000005")
    prefix_thread_id = UUID("52000000-0000-0000-0000-000000000006")
    infix_thread_id = UUID("52000000-0000-0000-0000-000000000007")
    now = datetime(2026, 1, 1, tzinfo=UTC)
    async with postgres_session_factory() as session:
        session.add_all(
            [
                Project(id=first_project_id, name="First search project"),
                Project(id=second_project_id, name="Second search project"),
                ChatThread(
                    id=repeated_thread_id,
                    project_id=first_project_id,
                    title="Repeated",
                    updated_at=now,
                ),
                ChatThread(
                    id=distinct_thread_id,
                    project_id=first_project_id,
                    title="Distinct",
                    updated_at=now + timedelta(seconds=1),
                ),
                ChatThread(
                    id=other_project_thread_id,
                    project_id=second_project_id,
                    title="Other project",
                    updated_at=now + timedelta(seconds=2),
                ),
                ChatThread(
                    id=math_thread_id,
                    project_id=first_project_id,
                    title="Math assistant",
                    updated_at=now + timedelta(seconds=3),
                ),
                ChatThread(
                    id=private_thread_id,
                    project_id=first_project_id,
                    title="Private reasoning",
                    updated_at=now + timedelta(seconds=4),
                ),
                ChatThread(
                    id=prefix_thread_id,
                    project_id=first_project_id,
                    title="Prefix match",
                    updated_at=now + timedelta(seconds=5),
                ),
                ChatThread(
                    id=infix_thread_id,
                    project_id=first_project_id,
                    title="Infix nonmatch",
                    updated_at=now + timedelta(seconds=6),
                ),
            ]
        )
        # Many tied hits from one thread must still consume only one result slot.
        for index in range(50):
            session.add(
                _message(
                    message_id=UUID(f"53000000-0000-0000-0000-{index + 1:012d}"),
                    thread_id=repeated_thread_id,
                    role=ChatMessageRole.human,
                    index=index,
                    text="alpha",
                )
            )
        session.add_all(
            [
                _message(
                    message_id=UUID("54000000-0000-0000-0000-000000000001"),
                    thread_id=distinct_thread_id,
                    role=ChatMessageRole.human,
                    index=0,
                    text="alpha",
                ),
                _message(
                    message_id=UUID("54000000-0000-0000-0000-000000000002"),
                    thread_id=other_project_thread_id,
                    role=ChatMessageRole.ai,
                    index=0,
                    text="alpha",
                ),
                _message(
                    message_id=UUID("54000000-0000-0000-0000-000000000003"),
                    thread_id=math_thread_id,
                    role=ChatMessageRole.ai,
                    index=0,
                    text=r"Original **Markdown**: $\alpha \leq \beta$.",
                ),
                _message(
                    message_id=UUID("54000000-0000-0000-0000-000000000004"),
                    thread_id=private_thread_id,
                    role=ChatMessageRole.ai,
                    index=0,
                    text="public unrelated answer",
                    reasoning="secretzirconium tool payload",
                ),
                _message(
                    message_id=UUID("54000000-0000-0000-0000-000000000005"),
                    thread_id=prefix_thread_id,
                    role=ChatMessageRole.human,
                    index=0,
                    text="microlocal homology",
                ),
                _message(
                    message_id=UUID("54000000-0000-0000-0000-000000000006"),
                    thread_id=infix_thread_id,
                    role=ChatMessageRole.human,
                    index=0,
                    text="ceramic topology",
                ),
            ]
        )
        await session.commit()

        service = ChatThreadSearchService(session)
        global_results = await service.search(query="alpha", project_id=None, limit=4)
        scoped_results = await service.search(
            query="alpha",
            project_id=first_project_id,
            limit=4,
        )
        latex_results = await service.search(
            query=r"\alpha \leq \beta",
            project_id=first_project_id,
            limit=10,
        )
        unicode_results = await service.search(
            query="α ≤ β",
            project_id=first_project_id,
            limit=10,
        )
        private_results = await service.search(
            query="secretzirconium",
            project_id=first_project_id,
            limit=10,
        )
        global_prefix_results = await service.search(
            query="mic",
            project_id=None,
            limit=10,
        )
        scoped_prefix_results = await service.search(
            query="mic",
            project_id=first_project_id,
            limit=10,
        )

    assert len({result.thread_id for result in global_results}) == 4
    assert repeated_thread_id in {result.thread_id for result in global_results}
    assert distinct_thread_id in {result.thread_id for result in global_results}
    assert other_project_thread_id in {result.thread_id for result in global_results}
    assert {result.project_name for result in global_results} == {
        "First search project",
        "Second search project",
    }
    assert other_project_thread_id not in {
        result.thread_id for result in scoped_results
    }
    assert [result.thread_id for result in latex_results] == [
        result.thread_id for result in unicode_results
    ]
    math_result = next(
        result for result in latex_results if result.thread_id == math_thread_id
    )
    assert math_result.winning_message_role == ChatMessageRole.ai
    assert math_result.excerpt == r"Original **Markdown**: $\alpha \leq \beta$."
    assert private_results == []
    assert [result.thread_id for result in global_prefix_results] == [prefix_thread_id]
    assert [result.thread_id for result in scoped_prefix_results] == [prefix_thread_id]
    assert infix_thread_id not in {result.thread_id for result in global_prefix_results}


async def test_real_fts_thread_ranking_uses_one_winner_and_stable_ties(
    postgres_session_factory,
) -> None:
    project_id = UUID("58000000-0000-0000-0000-000000000001")
    strong_thread_id = UUID("58000000-0000-0000-0000-000000000011")
    newer_tie_thread_id = UUID("58000000-0000-0000-0000-000000000012")
    same_time_low_thread_id = UUID("58000000-0000-0000-0000-000000000013")
    same_time_high_thread_id = UUID("58000000-0000-0000-0000-000000000014")
    older_tie_thread_id = UUID("58000000-0000-0000-0000-000000000015")
    repeated_weak_thread_id = UUID("58000000-0000-0000-0000-000000000016")
    strong_message_id = UUID("59000000-0000-0000-0000-000000000001")
    newer_tie_message_id = UUID("59000000-0000-0000-0000-000000000002")
    same_time_low_message_id = UUID("59000000-0000-0000-0000-000000000003")
    same_time_high_message_id = UUID("59000000-0000-0000-0000-000000000004")
    older_tie_message_id = UUID("59000000-0000-0000-0000-000000000005")
    repeated_winner_message_id = UUID("59000000-0000-0000-0000-000000000008")
    base_time = datetime(2026, 2, 1, tzinfo=UTC)
    weak_text = "rankoracle in one weak passage"
    strong_text = "rankoracle rankoracle rankoracle rankoracle rankoracle rankoracle"

    async with postgres_session_factory() as session:
        session.add(Project(id=project_id, name="Ranking oracle"))
        session.add_all(
            [
                ChatThread(
                    id=strong_thread_id,
                    project_id=project_id,
                    title="Strong",
                    updated_at=base_time,
                ),
                ChatThread(
                    id=newer_tie_thread_id,
                    project_id=project_id,
                    title="Newer tie",
                    updated_at=base_time + timedelta(days=5),
                ),
                ChatThread(
                    id=same_time_low_thread_id,
                    project_id=project_id,
                    title="Same-time low UUID",
                    updated_at=base_time + timedelta(days=4),
                ),
                ChatThread(
                    id=same_time_high_thread_id,
                    project_id=project_id,
                    title="Same-time high UUID",
                    updated_at=base_time + timedelta(days=4),
                ),
                ChatThread(
                    id=older_tie_thread_id,
                    project_id=project_id,
                    title="Older tie",
                    updated_at=base_time + timedelta(days=3),
                ),
                ChatThread(
                    id=repeated_weak_thread_id,
                    project_id=project_id,
                    title="Repeated weak",
                    updated_at=base_time + timedelta(days=2),
                ),
            ]
        )
        session.add_all(
            [
                _message(
                    message_id=strong_message_id,
                    thread_id=strong_thread_id,
                    role=ChatMessageRole.ai,
                    index=7,
                    text=strong_text,
                ),
                _message(
                    message_id=newer_tie_message_id,
                    thread_id=newer_tie_thread_id,
                    role=ChatMessageRole.human,
                    index=0,
                    text=weak_text,
                ),
                _message(
                    message_id=same_time_low_message_id,
                    thread_id=same_time_low_thread_id,
                    role=ChatMessageRole.ai,
                    index=2,
                    text=weak_text,
                ),
                _message(
                    message_id=same_time_high_message_id,
                    thread_id=same_time_high_thread_id,
                    role=ChatMessageRole.human,
                    index=3,
                    text=weak_text,
                ),
                _message(
                    message_id=older_tie_message_id,
                    thread_id=older_tie_thread_id,
                    role=ChatMessageRole.ai,
                    index=4,
                    text=weak_text,
                ),
                _message(
                    message_id=UUID("59000000-0000-0000-0000-000000000010"),
                    thread_id=repeated_weak_thread_id,
                    role=ChatMessageRole.human,
                    index=0,
                    text=weak_text,
                ),
                _message(
                    message_id=repeated_winner_message_id,
                    thread_id=repeated_weak_thread_id,
                    role=ChatMessageRole.ai,
                    index=1,
                    text=weak_text,
                ),
                _message(
                    message_id=UUID("59000000-0000-0000-0000-000000000009"),
                    thread_id=repeated_weak_thread_id,
                    role=ChatMessageRole.human,
                    index=2,
                    text=weak_text,
                ),
            ]
        )
        await session.commit()

        results = await ChatThreadSearchService(session).search(
            query="rankoracle",
            project_id=project_id,
            limit=6,
        )

    assert [
        (
            result.thread_id,
            result.winning_message_id,
            result.winning_message_role,
            result.winning_message_index,
            result.excerpt,
        )
        for result in results
    ] == [
        (
            strong_thread_id,
            strong_message_id,
            ChatMessageRole.ai,
            7,
            strong_text,
        ),
        (
            newer_tie_thread_id,
            newer_tie_message_id,
            ChatMessageRole.human,
            0,
            weak_text,
        ),
        (
            same_time_low_thread_id,
            same_time_low_message_id,
            ChatMessageRole.ai,
            2,
            weak_text,
        ),
        (
            same_time_high_thread_id,
            same_time_high_message_id,
            ChatMessageRole.human,
            3,
            weak_text,
        ),
        (
            older_tie_thread_id,
            older_tie_message_id,
            ChatMessageRole.ai,
            4,
            weak_text,
        ),
        (
            repeated_weak_thread_id,
            repeated_winner_message_id,
            ChatMessageRole.ai,
            1,
            weak_text,
        ),
    ]


async def test_simple_fts_retrieves_identifiers_math_aliases_and_unstemmed_terms(
    postgres_session_factory,
) -> None:
    project_id = UUID("5b000000-0000-0000-0000-000000000001")
    identifier_thread_id = UUID("5b000000-0000-0000-0000-000000000011")
    operator_thread_id = UUID("5b000000-0000-0000-0000-000000000012")
    singular_thread_id = UUID("5b000000-0000-0000-0000-000000000013")
    plural_thread_id = UUID("5b000000-0000-0000-0000-000000000014")
    async with postgres_session_factory() as session:
        session.add(Project(id=project_id, name="Simple vocabulary"))
        session.add_all(
            [
                ChatThread(
                    id=identifier_thread_id,
                    project_id=project_id,
                    title="Identifiers",
                ),
                ChatThread(
                    id=operator_thread_id,
                    project_id=project_id,
                    title="Operators",
                ),
                ChatThread(
                    id=singular_thread_id,
                    project_id=project_id,
                    title="Singular",
                ),
                ChatThread(
                    id=plural_thread_id,
                    project_id=project_id,
                    title="Plural",
                ),
            ]
        )
        session.add_all(
            [
                _message(
                    message_id=UUID("5c000000-0000-0000-0000-000000000001"),
                    thread_id=identifier_thread_id,
                    role=ChatMessageRole.human,
                    index=0,
                    text="Use x_i with tensor_map_v2.",
                ),
                _message(
                    message_id=UUID("5c000000-0000-0000-0000-000000000002"),
                    thread_id=operator_thread_id,
                    role=ChatMessageRole.ai,
                    index=0,
                    text=r"The set $A \cup B \subseteq \mathbb{R}$ is closed.",
                ),
                _message(
                    message_id=UUID("5c000000-0000-0000-0000-000000000003"),
                    thread_id=singular_thread_id,
                    role=ChatMessageRole.human,
                    index=0,
                    text="the theorem",
                ),
                _message(
                    message_id=UUID("5c000000-0000-0000-0000-000000000004"),
                    thread_id=plural_thread_id,
                    role=ChatMessageRole.human,
                    index=0,
                    text="theorems",
                ),
            ]
        )
        await session.commit()

        service = ChatThreadSearchService(session)

        async def thread_ids(query: str) -> set[UUID]:
            return {
                result.thread_id
                for result in await service.search(
                    query=query,
                    project_id=project_id,
                    limit=10,
                )
            }

        identifier_results = [
            await thread_ids(query) for query in ("x_i", "tensor_map_v2")
        ]
        cup_results = [await thread_ids(query) for query in (r"\cup", "∪", "cup")]
        set_results = [
            await thread_ids(query) for query in (r"\mathbb{R}", "ℝ", "reals")
        ]
        singular_results = await thread_ids("theorem")
        plural_results = await thread_ids("theorems")

    assert identifier_results == [{identifier_thread_id}] * 2
    assert cup_results == [{operator_thread_id}] * 3
    assert set_results == [{operator_thread_id}] * 3
    # Prefix semantics deliberately let singular `theorem` reach `theorems`,
    # while an explicit plural lexeme is not English-stemmed back to singular.
    assert singular_results == {singular_thread_id, plural_thread_id}
    assert plural_results == {plural_thread_id}


async def test_simple_prefix_fts_preserves_stopwords_and_rejects_operator_injection(
    postgres_session_factory,
) -> None:
    project_id = UUID("5a000000-0000-0000-0000-000000000001")
    thread_id = UUID("5a000000-0000-0000-0000-000000000002")
    message_id = UUID("5a000000-0000-0000-0000-000000000003")
    async with postgres_session_factory() as session:
        session.add(Project(id=project_id, name="Query safety"))
        session.add(
            ChatThread(id=thread_id, project_id=project_id, title="Query safety")
        )
        session.add(
            _message(
                message_id=message_id,
                thread_id=thread_id,
                role=ChatMessageRole.human,
                index=0,
                text="alpha the",
            )
        )
        await session.commit()

        service = ChatThreadSearchService(session)
        stopword_results = await service.search(
            query="the",
            project_id=project_id,
            limit=10,
        )
        for query in ("!!!", "OR --", "' : & | ( ) \\"):
            assert (
                await service.search(query=query, project_id=project_id, limit=10) == []
            )
        injected = await service.search(
            query="alpha | definitelyabsent:* & (theorem)",
            project_id=project_id,
            limit=10,
        )

    assert [result.thread_id for result in stopword_results] == [thread_id]
    assert [result.thread_id for result in injected] == [thread_id]


async def test_production_shaped_thread_search_plans_use_message_fts_gin_index(
    postgres_session_factory,
) -> None:
    first_project_id = UUID("55000000-0000-0000-0000-000000000001")
    second_project_id = UUID("55000000-0000-0000-0000-000000000002")
    thread_ids = (
        UUID("56000000-0000-0000-0000-000000000001"),
        UUID("56000000-0000-0000-0000-000000000002"),
        UUID("56000000-0000-0000-0000-000000000003"),
        UUID("56000000-0000-0000-0000-000000000004"),
    )
    async with postgres_session_factory() as session:
        session.add_all(
            [
                Project(id=first_project_id, name="First plan project"),
                Project(id=second_project_id, name="Second plan project"),
                *(
                    ChatThread(
                        id=thread_id,
                        project_id=(
                            first_project_id if index < 2 else second_project_id
                        ),
                        title=f"Search plan {index}",
                    )
                    for index, thread_id in enumerate(thread_ids)
                ),
            ]
        )
        await session.flush()
        await session.execute(
            text(
                """
                INSERT INTO chat_messages (
                    id, thread_id, role, parts_json, search_text,
                    canonical_index, metadata_json, turn_id
                )
                SELECT
                    (
                        '57000000-0000-0000-' ||
                        lpad(to_hex(series), 4, '0') || '-' ||
                        lpad(to_hex(series), 12, '0')
                    )::uuid,
                    (ARRAY[
                        CAST(:thread_1 AS uuid), CAST(:thread_2 AS uuid),
                        CAST(:thread_3 AS uuid), CAST(:thread_4 AS uuid)
                    ])[1 + (series % 4)],
                    'human',
                    jsonb_build_object(
                        'schema_version', 1,
                        'parts', jsonb_build_array(jsonb_build_object(
                            'id', 'part-' || series,
                            'type', 'text',
                            'text', repeat('realistically wide payload ', 320) || series,
                            'state', 'completed'
                        ))
                    ),
                    CASE WHEN series % 13 = 0
                        THEN 'planneedle repeated match ' || series
                        ELSE 'unrelated filler ' || series
                    END,
                    series,
                    NULL,
                    NULL
                FROM generate_series(1, 2400) AS series
                """
            ),
            {
                "thread_1": thread_ids[0],
                "thread_2": thread_ids[1],
                "thread_3": thread_ids[2],
                "thread_4": thread_ids[3],
            },
        )
        await session.commit()
        await session.execute(text("ANALYZE chat_messages"))

        plans: dict[UUID | None, str] = {}
        rendered_statements: dict[UUID | None, str] = {}
        for scope in (None, first_project_id):
            statement = _build_ranked_thread_search_statement(
                prefix_query=ChatSearchPrefixQuery("planneedle:*"),
                project_id=scope,
                result_limit=10,
            )
            compiled = statement.compile(
                dialect=postgresql.dialect(),
                compile_kwargs={"literal_binds": True},
            )
            rendered_statements[scope] = str(compiled)
            rows = (
                (
                    await session.execute(
                        text(
                            "EXPLAIN (ANALYZE, BUFFERS, VERBOSE, COSTS OFF, "
                            f"SUMMARY OFF) {compiled}"
                        )
                    )
                )
                .scalars()
                .all()
            )
            plans[scope] = "\n".join(str(row) for row in rows)

        service = ChatThreadSearchService(session)
        global_results = await service.search(
            query="planneedle",
            project_id=None,
            limit=10,
        )
        scoped_results = await service.search(
            query="planneedle",
            project_id=first_project_id,
            limit=10,
        )

    assert [result.thread_id for result in global_results] == list(thread_ids)
    assert [result.thread_id for result in scoped_results] == list(thread_ids[:2])
    expected_winner_ids = {
        thread_ids[0]: UUID("57000000-0000-0000-0034-000000000034"),
        thread_ids[1]: UUID("57000000-0000-0000-000d-00000000000d"),
        thread_ids[2]: UUID("57000000-0000-0000-001a-00000000001a"),
        thread_ids[3]: UUID("57000000-0000-0000-0027-000000000027"),
    }
    assert {
        result.thread_id: result.winning_message_id for result in global_results
    } == expected_winner_ids

    # Multiples of 13 distribute evenly across the four thread residues: the global
    # plan ranks 184 compact matches (46 per thread), and the project plan ranks 92.
    expected_match_counts = {None: 184, first_project_id: 92}
    for scope, plan in plans.items():
        assert CHAT_MESSAGE_SEARCH_TEXT_FTS_GIN_INDEX_NAME in plan, plan
        assert "Bitmap Index Scan" in plan or "Index Scan" in plan, plan
        assert "Seq Scan on chat_messages" not in plan, plan
        assert "WindowAgg" in plan, plan
        assert f"rows={expected_match_counts[scope]}" in plan, plan
        assert "Buffers:" in plan, plan

    scoped_plan = plans[first_project_id]
    assert "chat_threads" in scoped_plan, scoped_plan
    assert str(first_project_id) in scoped_plan, scoped_plan

    global_matching_sql = rendered_statements[None].split(
        "ranked_chat_messages AS",
        maxsplit=1,
    )[0]
    scoped_matching_sql = rendered_statements[first_project_id].split(
        "ranked_chat_messages AS",
        maxsplit=1,
    )[0]
    for matching_sql in (global_matching_sql, scoped_matching_sql):
        assert "chat_messages.parts_json" not in matching_sql
        assert "chat_messages.role" not in matching_sql
        assert "chat_messages.canonical_index" not in matching_sql
    assert "JOIN chat_threads" not in global_matching_sql
    assert "JOIN chat_threads" in scoped_matching_sql
    assert f"chat_threads.project_id = '{first_project_id}'" in scoped_matching_sql
