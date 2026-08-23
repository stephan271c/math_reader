"""Bounded document chat-anchor overlay HTTP contract tests."""

from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatThread
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
from app.documents.schemas import (
    CHAT_ANCHOR_OVERLAY_PAGE_INDEX_MAX,
    CHAT_ANCHOR_OVERLAY_PAGE_RANGE_MAX,
    CHAT_ANCHOR_OVERLAY_RESULT_MAX,
    THREAD_SELECTION_HIGHLIGHT_RESULT_MAX,
)
from tests.app.chat_message_test_support import stage_synthetic_chat_message


def _page(page_index: int, *rects: tuple[float, float, float, float]):
    return {
        "page_index": page_index,
        "rects": [{"x0": x0, "y0": y0, "x1": x1, "y1": y1} for x0, y0, x1, y1 in rects],
    }


async def _insert_anchor(
    session_factory,
    *,
    document_id,
    thread_id,
    text: str | None,
    pages: list[dict[str, object]],
    source: DocumentChatAnchorSource = DocumentChatAnchorSource.thread_anchor,
) -> UUID:
    async with session_factory() as session:
        anchor = DocumentChatAnchor(
            document_id=document_id,
            thread_id=thread_id,
            selected_text=text,
            pages_json=pages,
            source=source,
        )
        session.add(anchor)
        await session.flush()
        anchor_id = anchor.id
        await session.commit()
    return anchor_id


async def _insert_submitted_selection(
    session_factory,
    *,
    document_id,
    thread_id,
    pages: list[dict[str, object]],
    selection_index: int = 0,
) -> UUID:
    async with session_factory() as session:
        message = stage_synthetic_chat_message(
            session,
            message_id=uuid4(),
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="Selected text",
            turn_id=None,
        )
        anchor = DocumentChatAnchor(
            document_id=document_id,
            thread_id=thread_id,
            message_id=message.id,
            selection_index=selection_index,
            source=DocumentChatAnchorSource.submitted_selection,
            selected_text="must not be returned",
            pages_json=pages,
        )
        session.add(anchor)
        await session.flush()
        anchor_id = anchor.id
        await session.commit()
    return anchor_id


async def test_chat_anchor_overlay_is_compact_unicode_bounded_and_page_scoped(
    client,
    session_factory,
    app_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    _, out_of_range_thread_id = await app_factory.create_thread(project_id=project_id)
    selected_text = "😀" * 81 + "not displayed"
    anchor_id = await _insert_anchor(
        session_factory,
        document_id=document_id,
        thread_id=thread_id,
        text=selected_text,
        pages=[
            _page(1, (10, 20, 30, 40)),
        ],
    )
    await _insert_anchor(
        session_factory,
        document_id=document_id,
        thread_id=out_of_range_thread_id,
        text="out of range",
        pages=[_page(7, (1, 1, 2, 2))],
    )

    response = await client.get(
        f"/api/v1/documents/{document_id}/chat-anchors",
        params={"page_start": 1, "page_end": 2},
    )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "items": [
            {
                "id": str(anchor_id),
                "thread_id": str(thread_id),
                "preview": "😀" * 80,
                "pages": [
                    {
                        "page_index": 1,
                        "rect": {"x0": 10.0, "y0": 20.0, "x1": 30.0, "y1": 40.0},
                    },
                ],
            }
        ],
        "next_cursor": None,
    }
    assert set(response.json()["items"][0]) == {"id", "thread_id", "preview", "pages"}


async def test_chat_anchor_overlay_uses_server_preview_fallback(
    client,
    session_factory,
    app_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    thread_ids = [
        (await app_factory.create_thread(project_id=project_id))[1] for _ in range(2)
    ]
    for thread_id, text in zip(thread_ids, (None, ""), strict=True):
        await _insert_anchor(
            session_factory,
            document_id=document_id,
            thread_id=thread_id,
            text=text,
            pages=[_page(0, (1, 1, 2, 2))],
        )

    response = await client.get(
        f"/api/v1/documents/{document_id}/chat-anchors",
        params={"page_start": 0, "page_end": 0},
    )

    assert response.status_code == 200
    assert [item["preview"] for item in response.json()["items"]] == [
        "Open conversation",
        "Open conversation",
    ]


async def test_chat_anchor_overlay_requires_a_valid_bounded_page_range(
    client,
    app_factory,
) -> None:
    _, document_id = await app_factory.create_project_with_document()
    url = f"/api/v1/documents/{document_id}/chat-anchors"

    missing = await client.get(url)
    reversed_range = await client.get(url, params={"page_start": 3, "page_end": 2})
    maximum_range = await client.get(
        url,
        params={
            "page_start": 0,
            "page_end": CHAT_ANCHOR_OVERLAY_PAGE_RANGE_MAX - 1,
        },
    )
    oversized = await client.get(
        url,
        params={
            "page_start": 0,
            "page_end": CHAT_ANCHOR_OVERLAY_PAGE_RANGE_MAX,
        },
    )

    assert missing.status_code == 422
    assert maximum_range.status_code == 200
    for response in (reversed_range, oversized):
        assert response.status_code == 422
        assert response.json()["error"]["code"] == (
            "document_chat_anchor_page_range_invalid"
        )


async def test_chat_anchor_overlay_rejects_page_indexes_above_database_integer_range(
    client,
    app_factory,
) -> None:
    _, document_id = await app_factory.create_project_with_document()
    oversized_page_index = CHAT_ANCHOR_OVERLAY_PAGE_INDEX_MAX + 1

    response = await client.get(
        f"/api/v1/documents/{document_id}/chat-anchors",
        params={
            "page_start": oversized_page_index,
            "page_end": oversized_page_index,
        },
    )

    assert response.status_code == 422


async def test_chat_anchor_overlay_uses_hard_keyset_pages_and_scoped_cursor(
    client,
    session_factory,
    app_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    async with session_factory() as session:
        threads = [
            ChatThread(project_id=project_id, title=f"Thread {index}")
            for index in range(250)
        ]
        session.add_all(threads)
        await session.flush()
        session.add_all(
            [
                DocumentChatAnchor(
                    document_id=document_id,
                    thread_id=thread.id,
                    selected_text=f"anchor {index}",
                    pages_json=[_page(0, (1, 1, 2, 2))],
                    source=DocumentChatAnchorSource.thread_anchor,
                )
                for index, thread in enumerate(threads)
            ]
        )
        await session.commit()

    url = f"/api/v1/documents/{document_id}/chat-anchors"
    responses = []
    cursor = None
    while True:
        response = await client.get(
            url,
            params={
                "page_start": 0,
                "page_end": 0,
                **({"cursor": cursor} if cursor else {}),
            },
        )
        assert response.status_code == 200, response.text
        responses.append(response.json())
        cursor = response.json()["next_cursor"]
        if cursor is None:
            break

    assert [len(response["items"]) for response in responses] == [
        CHAT_ANCHOR_OVERLAY_RESULT_MAX,
        CHAT_ANCHOR_OVERLAY_RESULT_MAX,
        50,
    ]
    anchor_ids = [item["id"] for response in responses for item in response["items"]]
    assert len(anchor_ids) == len(set(anchor_ids)) == 250

    wrong_range = await client.get(
        url,
        params={
            "page_start": 1,
            "page_end": 1,
            "cursor": responses[0]["next_cursor"],
        },
    )
    malformed = await client.get(
        url,
        params={"page_start": 0, "page_end": 0, "cursor": "not-a-cursor"},
    )
    for response in (wrong_range, malformed):
        assert response.status_code == 422
        assert response.json()["error"]["code"] == (
            "document_chat_anchor_cursor_invalid"
        )


async def test_manual_chat_anchor_mutation_routes_are_removed(
    client,
    app_factory,
) -> None:
    _, document_id = await app_factory.create_project_with_document()
    url = f"/api/v1/documents/{document_id}/chat-anchors"

    create = await client.post(url, json={})
    delete = await client.delete(f"{url}/{UUID(int=1)}")

    assert create.status_code == 405
    assert delete.status_code == 404


async def test_selected_thread_highlights_return_only_exact_linked_geometry(
    client,
    session_factory,
    app_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    _, other_thread_id = await app_factory.create_thread(project_id=project_id)
    pages = [
        _page(1, (10, 20, 30, 40), (11, 41, 31, 50)),
        _page(2, (1, 2, 3, 4)),
        _page(9, (5, 6, 7, 8)),
    ]
    await _insert_submitted_selection(
        session_factory,
        document_id=document_id,
        thread_id=thread_id,
        pages=pages,
    )
    await _insert_submitted_selection(
        session_factory,
        document_id=document_id,
        thread_id=other_thread_id,
        pages=[_page(1, (100, 100, 110, 110))],
    )
    async with session_factory() as session:
        session.add(
            DocumentChatAnchor(
                document_id=document_id,
                thread_id=thread_id,
                source=DocumentChatAnchorSource.manual,
                selected_text="manual",
                pages_json=[_page(1, (200, 200, 210, 210))],
            )
        )
        await session.commit()
        session.add(
            DocumentChatAnchor(
                document_id=document_id,
                thread_id=thread_id,
                source=DocumentChatAnchorSource.submitted_selection,
                selection_index=9,
                selected_text=None,
                pages_json=[_page(1, (300, 300, 310, 310))],
            )
        )
        with pytest.raises(IntegrityError):
            await session.commit()
        await session.rollback()

    response = await client.get(
        f"/api/v1/documents/{document_id}/chat-threads/{thread_id}/selection-highlights",
        params={"page_start": 1, "page_end": 2},
    )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "items": [
            {
                "page_index": 1,
                "rect": {"x0": 10.0, "y0": 20.0, "x1": 30.0, "y1": 40.0},
            },
            {
                "page_index": 1,
                "rect": {"x0": 11.0, "y0": 41.0, "x1": 31.0, "y1": 50.0},
            },
            {
                "page_index": 2,
                "rect": {"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0},
            },
        ],
        "next_cursor": None,
    }
    assert set(response.json()["items"][0]) == {"page_index", "rect"}


async def test_selected_thread_highlights_paginate_rectangles_and_bind_cursor_scope(
    client,
    session_factory,
    app_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    rects = [(float(index), 1.0, float(index + 1), 2.0) for index in range(205)]
    await _insert_submitted_selection(
        session_factory,
        document_id=document_id,
        thread_id=thread_id,
        pages=[_page(3, *rects)],
    )
    url = (
        f"/api/v1/documents/{document_id}/chat-threads/{thread_id}/selection-highlights"
    )
    pages = []
    cursor = None
    while True:
        response = await client.get(
            url,
            params={
                "page_start": 3,
                "page_end": 3,
                **({"cursor": cursor} if cursor else {}),
            },
        )
        assert response.status_code == 200, response.text
        pages.append(response.json())
        cursor = response.json()["next_cursor"]
        if cursor is None:
            break

    assert [len(page["items"]) for page in pages] == [
        THREAD_SELECTION_HIGHLIGHT_RESULT_MAX,
        THREAD_SELECTION_HIGHLIGHT_RESULT_MAX,
        5,
    ]
    assert [item["rect"]["x0"] for page in pages for item in page["items"]] == [
        float(index) for index in range(205)
    ]

    wrong_range = await client.get(
        url,
        params={
            "page_start": 2,
            "page_end": 3,
            "cursor": pages[0]["next_cursor"],
        },
    )
    malformed = await client.get(
        url,
        params={"page_start": 3, "page_end": 3, "cursor": "bad"},
    )
    for response in (wrong_range, malformed):
        assert response.status_code == 422
        assert response.json()["error"]["code"] == (
            "thread_selection_highlight_cursor_invalid"
        )


async def test_selected_thread_highlights_do_not_leak_missing_or_foreign_scope(
    client,
    app_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    _, foreign_document_id = await app_factory.create_project_with_document()
    params = {"page_start": 0, "page_end": 0}

    missing_thread = await client.get(
        f"/api/v1/documents/{document_id}/chat-threads/{uuid4()}/selection-highlights",
        params=params,
    )
    foreign_document = await client.get(
        f"/api/v1/documents/{foreign_document_id}/chat-threads/{thread_id}/selection-highlights",
        params=params,
    )

    assert missing_thread.status_code == 404
    assert missing_thread.json()["error"]["code"] == "chat_thread_not_found"
    assert foreign_document.status_code == 404
    assert foreign_document.json()["error"]["code"] == "document_not_found"
