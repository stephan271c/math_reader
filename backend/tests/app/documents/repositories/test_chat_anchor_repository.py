from types import SimpleNamespace

from sqlalchemy import event, select, true
from sqlalchemy.dialects import postgresql

from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository


def _page(page_index: int) -> list[dict[str, object]]:
    return [
        {
            "page_index": page_index,
            "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
        }
    ]


async def test_overlay_query_filters_in_database_and_projects_only_bounded_fields(
    session_factory,
    app_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    _, out_of_range_thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        in_range = DocumentChatAnchor(
            document_id=document_id,
            thread_id=thread_id,
            selected_text="😀" * 10_000,
            pages_json=_page(2),
            source_offsets_json={"start": 1, "end": 9_999},
            sentence_indices_json=list(range(1_000)),
            source=DocumentChatAnchorSource.thread_anchor,
        )
        out_of_range = DocumentChatAnchor(
            document_id=document_id,
            thread_id=out_of_range_thread_id,
            selected_text="must not be returned",
            pages_json=_page(9),
            source_offsets_json={"start": 2, "end": 5},
            sentence_indices_json=[1, 2],
            source=DocumentChatAnchorSource.thread_anchor,
        )
        session.add_all([in_range, out_of_range])
        await session.commit()

        statements: list[str] = []

        def capture_statement(_connection, _cursor, statement, *_args) -> None:
            statements.append(statement)

        assert session.bind is not None
        event.listen(
            session.bind.sync_engine, "before_cursor_execute", capture_statement
        )
        try:
            rows, next_cursor = await DocumentChatAnchorRepository(
                session
            ).list_chat_anchor_overlays(
                document_id=document_id,
                page_start=2,
                page_end=2,
                cursor=None,
                limit=100,
            )
        finally:
            event.remove(
                session.bind.sync_engine, "before_cursor_execute", capture_statement
            )

    assert [row.id for row in rows] == [in_range.id]
    assert rows[0].preview == "😀" * 80
    assert next_cursor is None
    assert not hasattr(rows[0], "source_offsets_json")
    assert not hasattr(rows[0], "sentence_indices_json")
    assert not hasattr(rows[0], "selected_text")
    query = next(statement for statement in statements if "json_each" in statement)
    select_list = query.split("FROM document_chat_anchors", 1)[0]
    assert "substr(document_chat_anchors.selected_text" in select_list
    assert "document_chat_anchors.source_offsets_json" not in query
    assert "document_chat_anchors.sentence_indices_json" not in query
    assert "document_chat_anchors.created_at" not in query
    assert "document_chat_anchors.updated_at" not in query


def test_postgres_overlay_overlap_uses_jsonb_array_elements_projection() -> None:
    dialect = postgresql.dialect()
    repository = DocumentChatAnchorRepository(
        SimpleNamespace(get_bind=lambda: SimpleNamespace(dialect=dialect))
    )
    predicate = repository._page_overlap_predicate(page_start=3, page_end=5)

    statement = str(
        select(DocumentChatAnchor.id).where(predicate).compile(dialect=dialect)
    )

    assert "jsonb_array_elements(document_chat_anchors.pages_json)" in statement
    assert "AS anchor_page(value)" in statement
    assert "anchor_page.value ->>" in statement


def test_postgres_highlight_projection_expands_exact_pages_and_rectangles() -> None:
    dialect = postgresql.dialect()
    repository = DocumentChatAnchorRepository(
        SimpleNamespace(get_bind=lambda: SimpleNamespace(dialect=dialect))
    )
    page, rect, page_position, rect_position, page_index = (
        repository._selection_rectangle_projection()
    )

    statement = str(
        select(page_position, rect_position, page_index, rect.c.value)
        .select_from(DocumentChatAnchor)
        .join(page, true())
        .join(rect, true())
        .compile(dialect=dialect)
    )

    assert (
        "jsonb_array_elements(document_chat_anchors.pages_json) WITH ORDINALITY"
        in statement
    )
    assert "AS selection_page(value, position)" in statement
    assert "jsonb_array_elements(selection_page.value ->" in statement
    assert "AS selection_rect(value, position)" in statement
