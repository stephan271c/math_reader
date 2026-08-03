"""Bounded document chat-anchor overlay HTTP contract tests."""

from uuid import UUID

from app.documents.models import DocumentChatAnchor
from app.documents.schemas import (
    CHAT_ANCHOR_OVERLAY_PAGE_INDEX_MAX,
    CHAT_ANCHOR_OVERLAY_PAGE_RANGE_MAX,
    CHAT_ANCHOR_OVERLAY_RESULT_MAX,
)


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
) -> UUID:
    async with session_factory() as session:
        anchor = DocumentChatAnchor(
            document_id=document_id,
            thread_id=thread_id,
            selected_text=text,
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
    selected_text = "😀" * 81 + "not displayed"
    anchor_id = await _insert_anchor(
        session_factory,
        document_id=document_id,
        thread_id=thread_id,
        text=selected_text,
        pages=[
            _page(1, (10, 20, 30, 40), (4, 22, 50, 60)),
            _page(1, (8, 2, 20, 35)),
            _page(2, (100, 110, 120, 130)),
            _page(9, (1, 1, 2, 2)),
        ],
    )
    await _insert_anchor(
        session_factory,
        document_id=document_id,
        thread_id=thread_id,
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
                        "rect": {"x0": 4.0, "y0": 2.0, "x1": 50.0, "y1": 60.0},
                    },
                    {
                        "page_index": 2,
                        "rect": {
                            "x0": 100.0,
                            "y0": 110.0,
                            "x1": 120.0,
                            "y1": 130.0,
                        },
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
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    for text in (None, ""):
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
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        session.add_all(
            [
                DocumentChatAnchor(
                    document_id=document_id,
                    thread_id=thread_id,
                    selected_text=f"anchor {index}",
                    pages_json=[_page(0, (1, 1, 2, 2))],
                )
                for index in range(250)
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
