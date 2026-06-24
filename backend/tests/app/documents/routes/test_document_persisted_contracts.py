from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.models import DocumentArtifact, DocumentChatAnchor
from app.documents.serialization.documents import serialize_chat_anchor


def _valid_pages_json() -> list[dict[str, object]]:
    return [
        {
            "page_index": 0,
            "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}],
        }
    ]


def _chat_anchor_context(
    *,
    pages_json: object | None = None,
    source_offsets_json: object | None = None,
    sentence_indices_json: object | None = None,
):
    now = datetime.now(UTC)
    return SimpleNamespace(
        id=uuid4(),
        document_id=uuid4(),
        thread_id=uuid4(),
        message_id=None,
        selected_text="persisted anchor",
        pages_json=_valid_pages_json() if pages_json is None else pages_json,
        source_offsets_json=source_offsets_json,
        sentence_indices_json=sentence_indices_json,
        created_at=now,
        updated_at=now,
    )


async def _uploaded_document_and_thread(client, pdf_bytes: bytes):
    project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper.pdf"},
    )
    assert upload.status_code == 201
    document = upload.json()
    thread_response = await client.post(
        f"/api/v1/projects/{project['id']}/chat/threads",
        json={"title": "First project chat"},
    )
    assert thread_response.status_code == 201
    return document, thread_response.json()


async def _insert_persisted_chat_anchor(
    session_factory,
    *,
    document_id: str,
    thread_id: str,
    pages_json: object | None = None,
    source_offsets_json: object | None = None,
    sentence_indices_json: object | None = None,
) -> UUID:
    async with session_factory() as session:
        anchor = DocumentChatAnchor(
            document_id=UUID(document_id),
            thread_id=UUID(thread_id),
            selected_text="persisted anchor",
            pages_json=_valid_pages_json() if pages_json is None else pages_json,
            source_offsets_json=source_offsets_json,
            sentence_indices_json=sentence_indices_json,
        )
        session.add(anchor)
        await session.flush()
        anchor_id = anchor.id
        await session.commit()
        return anchor_id


@pytest.mark.parametrize(
    ("pages_json", "expected_path", "expected_reason"),
    [
        (
            {"page_index": 0, "rects": []},
            "pages_json:",
            "Input should be a valid list",
        ),
        ([{"rects": []}], "pages_json[0].page_index:", "Field required"),
        (
            [{"page_index": 0, "rects": [], "unexpected": True}],
            "pages_json[0].unexpected:",
            "Extra inputs are not permitted",
        ),
        (
            [{"page_index": 0, "rects": [{"x0": 0, "y0": 0, "x1": 10}]}],
            "pages_json[0].rects[0].y1:",
            "Field required",
        ),
        (
            [
                {
                    "page_index": 0,
                    "rects": [{"x0": "0", "y0": 0, "x1": 10, "y1": 5}],
                }
            ],
            "pages_json[0].rects[0].x0:",
            "persisted anchor coordinates must be numeric",
        ),
        (
            [
                {
                    "page_index": 0,
                    "rects": [{"x0": 10, "y0": 5, "x1": 0, "y1": 1}],
                }
            ],
            "pages_json[0].rects[0]:",
            "persisted anchor rect must have positive non-reversed area",
        ),
    ],
)
def test_chat_anchor_serialization_reports_persisted_page_contract_detail(
    pages_json: object,
    expected_path: str,
    expected_reason: str,
) -> None:
    anchor = _chat_anchor_context(pages_json=pages_json)

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        serialize_chat_anchor(anchor)

    message = str(exc_info.value)
    assert f"document_id={anchor.document_id}" in message
    assert f"anchor_id={anchor.id}" in message
    assert expected_path in message
    assert expected_reason in message


@pytest.mark.parametrize(
    ("source_offsets_json", "expected_path", "expected_reason"),
    [
        (
            ["not offsets"],
            "source_offsets_json:",
            "Input should be a valid dictionary",
        ),
        (
            {"start": "10", "end": 20},
            "source_offsets_json.start:",
            "selection offsets must be strict integers or null",
        ),
        (
            {"start": 20, "end": 10},
            "source_offsets_json:",
            "selection offsets must satisfy start < end",
        ),
        (
            {"start": 10, "end": 20, "extra": 30},
            "source_offsets_json.extra:",
            "Extra inputs are not permitted",
        ),
    ],
)
def test_chat_anchor_serialization_reports_persisted_source_offset_contract_detail(
    source_offsets_json: object,
    expected_path: str,
    expected_reason: str,
) -> None:
    anchor = _chat_anchor_context(source_offsets_json=source_offsets_json)

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        serialize_chat_anchor(anchor)

    message = str(exc_info.value)
    assert f"document_id={anchor.document_id}" in message
    assert f"anchor_id={anchor.id}" in message
    assert expected_path in message
    assert expected_reason in message


@pytest.mark.parametrize(
    ("sentence_indices_json", "expected_path", "expected_reason"),
    [
        (["1"], "sentence_indices_json[0]:", "valid integer"),
        ([True], "sentence_indices_json[0]:", "valid integer"),
        ([-1], "sentence_indices_json[0]:", "greater than or equal to 0"),
        ([1.0], "sentence_indices_json[0]:", "valid integer"),
        ((0, 2), "sentence_indices_json:", "valid list"),
    ],
)
def test_chat_anchor_serialization_reports_persisted_sentence_index_contract_detail(
    sentence_indices_json: object,
    expected_path: str,
    expected_reason: str,
) -> None:
    anchor = _chat_anchor_context(sentence_indices_json=sentence_indices_json)

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        serialize_chat_anchor(anchor)

    message = str(exc_info.value)
    assert f"document_id={anchor.document_id}" in message
    assert f"anchor_id={anchor.id}" in message
    assert expected_path in message
    assert expected_reason in message


async def test_document_chat_anchor_list_serializes_valid_persisted_anchor(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document, thread = await _uploaded_document_and_thread(client, pdf_bytes)
    anchor_id = await _insert_persisted_chat_anchor(
        session_factory,
        document_id=document["id"],
        thread_id=thread["id"],
        source_offsets_json={"start": 10, "end": 20},
    )

    response = await client.get(f"/api/v1/documents/{document['id']}/chat-anchors")

    assert response.status_code == 200
    assert response.json() == [
        {
            "id": str(anchor_id),
            "document_id": document["id"],
            "thread_id": thread["id"],
            "message_id": None,
            "selected_text": "persisted anchor",
            "pages": _valid_pages_json(),
            "source_offsets": {"start": 10, "end": 20},
            "sentence_indices": None,
            "created_at": response.json()[0]["created_at"],
            "updated_at": response.json()[0]["updated_at"],
        }
    ]


@pytest.mark.parametrize(
    ("pages_json", "expected_path", "expected_reason"),
    [
        ({"page_index": 0, "rects": []}, "pages_json:", "valid list"),
        (
            [
                {
                    "page_index": 0,
                    "rects": [{"x0": "0", "y0": 0, "x1": 10, "y1": 5}],
                }
            ],
            "pages_json[0].rects[0].x0:",
            "coordinates must be numeric",
        ),
        (
            [
                {
                    "page_index": 0,
                    "rects": [{"x0": 10, "y0": 5, "x1": 0, "y1": 1}],
                }
            ],
            "pages_json[0].rects[0]:",
            "positive non-reversed area",
        ),
    ],
)
async def test_document_chat_anchor_list_reports_malformed_persisted_page_detail(
    client,
    session_factory,
    pdf_bytes: bytes,
    pages_json: object,
    expected_path: str,
    expected_reason: str,
) -> None:
    document, thread = await _uploaded_document_and_thread(client, pdf_bytes)
    await _insert_persisted_chat_anchor(
        session_factory,
        document_id=document["id"],
        thread_id=thread["id"],
        pages_json=pages_json,
    )

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        await client.get(f"/api/v1/documents/{document['id']}/chat-anchors")

    message = str(exc_info.value)
    assert f"document_id={document['id']}" in message
    assert expected_path in message
    assert expected_reason in message


@pytest.mark.parametrize(
    ("source_offsets_json", "expected_path", "expected_reason"),
    [
        (["not offsets"], "source_offsets_json:", "valid dictionary"),
        (
            {"start": "10", "end": 20},
            "source_offsets_json.start:",
            "strict integers or null",
        ),
    ],
)
async def test_document_chat_anchor_list_reports_malformed_persisted_offset_detail(
    client,
    session_factory,
    pdf_bytes: bytes,
    source_offsets_json: object,
    expected_path: str,
    expected_reason: str,
) -> None:
    document, thread = await _uploaded_document_and_thread(client, pdf_bytes)
    await _insert_persisted_chat_anchor(
        session_factory,
        document_id=document["id"],
        thread_id=thread["id"],
        source_offsets_json=source_offsets_json,
    )

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        await client.get(f"/api/v1/documents/{document['id']}/chat-anchors")

    message = str(exc_info.value)
    assert f"document_id={document['id']}" in message
    assert expected_path in message
    assert expected_reason in message


@pytest.mark.parametrize(
    ("sentence_indices_json", "expected_path", "expected_reason"),
    [
        (["1"], "sentence_indices_json[0]:", "valid integer"),
        ([True], "sentence_indices_json[0]:", "valid integer"),
        ([-1], "sentence_indices_json[0]:", "greater than or equal to 0"),
        ([1.0], "sentence_indices_json[0]:", "valid integer"),
        ({"indices": [0, 2]}, "sentence_indices_json:", "valid list"),
    ],
)
async def test_document_chat_anchor_list_reports_malformed_persisted_sentence_indices_detail(
    client,
    session_factory,
    pdf_bytes: bytes,
    sentence_indices_json: object,
    expected_path: str,
    expected_reason: str,
) -> None:
    document, thread = await _uploaded_document_and_thread(client, pdf_bytes)
    await _insert_persisted_chat_anchor(
        session_factory,
        document_id=document["id"],
        thread_id=thread["id"],
        sentence_indices_json=sentence_indices_json,
    )

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        await client.get(f"/api/v1/documents/{document['id']}/chat-anchors")

    message = str(exc_info.value)
    assert f"document_id={document['id']}" in message
    assert expected_path in message
    assert expected_reason in message


async def test_document_chat_anchor_create_rejects_malformed_request_source_offsets(
    client,
    pdf_bytes: bytes,
) -> None:
    document, thread = await _uploaded_document_and_thread(client, pdf_bytes)

    response = await client.post(
        f"/api/v1/documents/{document['id']}/chat-anchors",
        json={
            "thread_id": thread["id"],
            "selected_text": "selected integral",
            "pages": _valid_pages_json(),
            "source_offsets": {"start": "10", "end": 20},
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize("annotated_pdf", [b"", b"not a pdf"])
async def test_get_document_pdf_rejects_malformed_persisted_annotated_pdf(
    client,
    session_factory,
    pdf_bytes: bytes,
    annotated_pdf: bytes,
) -> None:
    document, _thread = await _uploaded_document_and_thread(client, pdf_bytes)

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, UUID(document["id"]))
        assert artifact is not None
        artifact.annotated_pdf = annotated_pdf
        await session.commit()

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        await client.get(f"/api/v1/documents/{document['id']}/pdf")

    message = str(exc_info.value)
    assert f"document_id={document['id']}" in message
    assert "annotated_pdf" in message


@pytest.mark.parametrize("source_pdf", [b"", b"not a pdf"])
async def test_get_document_pdf_rejects_malformed_persisted_source_pdf(
    client,
    session_factory,
    pdf_bytes: bytes,
    source_pdf: bytes,
) -> None:
    document, _thread = await _uploaded_document_and_thread(client, pdf_bytes)

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, UUID(document["id"]))
        assert artifact is not None
        artifact.source_pdf = source_pdf
        artifact.annotated_pdf = None
        await session.commit()

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        await client.get(f"/api/v1/documents/{document['id']}/pdf")

    message = str(exc_info.value)
    assert f"document_id={document['id']}" in message
    assert "source_pdf" in message


@pytest.mark.parametrize("source_pdf", [b"", b"not a pdf"])
async def test_get_original_document_pdf_rejects_malformed_persisted_source_pdf(
    client,
    session_factory,
    pdf_bytes: bytes,
    source_pdf: bytes,
) -> None:
    document, _thread = await _uploaded_document_and_thread(client, pdf_bytes)

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, UUID(document["id"]))
        assert artifact is not None
        artifact.source_pdf = source_pdf
        await session.commit()

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        await client.get(f"/api/v1/documents/{document['id']}/pdf/original")

    message = str(exc_info.value)
    assert f"document_id={document['id']}" in message
    assert "source_pdf" in message
