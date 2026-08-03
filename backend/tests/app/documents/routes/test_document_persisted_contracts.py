from uuid import UUID

import pytest

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentArtifact, DocumentChatAnchor
from tests.app.chat_streaming_helpers import _create_chat_thread


async def _uploaded_document_and_thread(client, pdf_bytes: bytes):
    project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201, upload.text
    thread = await _create_chat_thread(client, project["id"], title="Project chat")
    return upload.json(), thread


async def test_chat_anchor_overlay_reports_malformed_persisted_page_detail(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document, thread = await _uploaded_document_and_thread(client, pdf_bytes)
    async with session_factory() as session:
        session.add(
            DocumentChatAnchor(
                document_id=UUID(document["id"]),
                thread_id=UUID(thread["id"]),
                selected_text="malformed anchor",
                pages_json=[{"page_index": 0, "rects": []}],
                source=DocumentChatAnchorSource.thread_anchor,
            )
        )
        await session.commit()

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        await client.get(
            f"/api/v1/documents/{document['id']}/chat-anchors",
            params={"page_start": 0, "page_end": 0},
        )

    message = str(exc_info.value)
    assert f"document_id={document['id']}" in message
    assert "pages_json[0].rects" in message
    assert "at least 1 item" in message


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
        await session.commit()

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        await client.get(f"/api/v1/documents/{document['id']}/pdf")

    message = str(exc_info.value)
    assert f"document_id={document['id']}" in message
    assert "source_pdf" in message
