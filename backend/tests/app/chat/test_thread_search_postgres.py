from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from sqlalchemy import text
from sqlalchemy.dialects import postgresql

from app.chat.enums import ChatMessageRole
from app.chat.message_parts import (
    MessagePartsDocument,
    StoredReasoningPart,
    StoredTextPart,
    message_parts_to_storage,
)
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import _build_ranked_thread_search_statement
from app.chat.search import ChatThreadSearchService
from app.chat.search_projection import (
    CHAT_MESSAGE_SEARCH_TEXT_BM25_INDEX_NAME,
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
            ),
        )
    document = MessagePartsDocument(schema_version=1, parts=tuple(parts))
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


async def test_real_bm25_search_expands_distinct_threads_and_respects_scope(
    postgres_session_factory,
) -> None:
    first_project_id = UUID("51000000-0000-0000-0000-000000000001")
    second_project_id = UUID("51000000-0000-0000-0000-000000000002")
    repeated_thread_id = UUID("52000000-0000-0000-0000-000000000001")
    distinct_thread_id = UUID("52000000-0000-0000-0000-000000000002")
    other_project_thread_id = UUID("52000000-0000-0000-0000-000000000003")
    math_thread_id = UUID("52000000-0000-0000-0000-000000000004")
    private_thread_id = UUID("52000000-0000-0000-0000-000000000005")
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
            ]
        )
        # Fifty tied hits from one thread occupy the initial candidate window.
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


async def test_production_shaped_thread_search_plans_use_message_bm25_index(
    postgres_session_factory,
) -> None:
    project_id = UUID("55000000-0000-0000-0000-000000000001")
    thread_id = UUID("56000000-0000-0000-0000-000000000001")
    async with postgres_session_factory() as session:
        session.add(Project(id=project_id, name="Search plan"))
        session.add(
            ChatThread(id=thread_id, project_id=project_id, title="Search plan")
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
                    :thread_id,
                    'human',
                    json_build_object(
                        'schema_version', 1,
                        'parts', json_build_array(json_build_object(
                            'id', 'part-' || series,
                            'type', 'text',
                            'text', 'filler ' || series,
                            'state', 'completed'
                        ))
                    ),
                    CASE WHEN series % 10 = 0
                        THEN 'indexable filler ' || series
                        ELSE 'unrelated filler ' || series
                    END,
                    series,
                    NULL,
                    NULL
                FROM generate_series(1, 1000) AS series
                """
            ),
            {"thread_id": thread_id},
        )
        await session.commit()
        await session.execute(text("ANALYZE chat_messages"))

        plans: list[str] = []
        for scope in (None, project_id):
            statement = _build_ranked_thread_search_statement(
                normalized_query="indexable",
                project_id=scope,
                candidate_limit=50,
                result_limit=10,
            )
            compiled = statement.compile(
                dialect=postgresql.dialect(),
                compile_kwargs={"literal_binds": True},
            )
            rows = (
                (await session.execute(text(f"EXPLAIN (COSTS OFF) {compiled}")))
                .scalars()
                .all()
            )
            plans.append("\n".join(str(row) for row in rows))

    for plan in plans:
        assert (
            "Index Scan using "
            f"{CHAT_MESSAGE_SEARCH_TEXT_BM25_INDEX_NAME} on chat_messages"
        ) in plan
        assert "Order By: (search_text <@>" in plan
        assert "Seq Scan on chat_messages" not in plan
