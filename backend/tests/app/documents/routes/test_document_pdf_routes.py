"""Document PDF display and annotation HTTP ownership tests."""

from __future__ import annotations

import hashlib

import pytest

from app.documents.enums import DocumentStatus
from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.models import Document, DocumentArtifact
from tests.ocr_source_fixtures import one_page_pdf_with_text


async def test_get_document_pdf_returns_source_bytes(
    client,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(
        source_pdf=pdf_bytes,
        annotated_pdf=None,
    )

    response = await client.get(f"/api/v1/documents/{document_id}/pdf")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert "inline; filename=" in response.headers["content-disposition"]
    assert response.content == pdf_bytes


async def test_annotated_pdf_save_serves_display_copy_and_preserves_originals(
    client,
    session_factory,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    annotated_pdf = one_page_pdf_with_text("Annotated display copy.")
    document_id = await app_factory.create_ocr_ready_document(
        title="paper.pdf",
        original_filename="paper.pdf",
        source_pdf=pdf_bytes,
        ocr_markdown="ocr",
        ocr_blocks_json=[],
        rag_manifest_json={"chunks": 1},
    )

    save = await client.put(
        f"/api/v1/documents/{document_id}/pdf/annotated",
        files={"file": ("paper-annotated.pdf", annotated_pdf, "application/pdf")},
    )
    assert save.status_code == 200
    assert save.json() == {
        "document_id": str(document_id),
        "annotation_revision": 1,
        "annotated_pdf_sha256": hashlib.sha256(annotated_pdf).hexdigest(),
        "has_annotated_pdf": True,
    }

    display = await client.get(f"/api/v1/documents/{document_id}/pdf")
    assert display.status_code == 200
    assert display.content == annotated_pdf

    original = await client.get(f"/api/v1/documents/{document_id}/pdf/original")
    assert original.status_code == 200
    assert original.content == pdf_bytes

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert stored is not None
        assert artifact is not None
        assert stored.status == DocumentStatus.ocr_ready
        assert stored.checksum_sha256 == hashlib.sha256(pdf_bytes).hexdigest()
        assert artifact.source_pdf == pdf_bytes
        assert artifact.annotated_pdf == annotated_pdf
        assert artifact.ocr_markdown == "ocr"
        assert artifact.ocr_blocks_json == []
        assert artifact.rag_manifest_json == {"chunks": 1}

    reset = await client.delete(f"/api/v1/documents/{document_id}/pdf/annotated")
    assert reset.status_code == 200
    assert reset.json()["annotation_revision"] == 2
    assert reset.json()["has_annotated_pdf"] is False

    fallback = await client.get(f"/api/v1/documents/{document_id}/pdf")
    assert fallback.status_code == 200
    assert fallback.content == pdf_bytes


async def test_annotated_pdf_save_rejects_non_pdf(
    client,
    session_factory,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(
        source_pdf=pdf_bytes,
        annotated_pdf=None,
    )

    response = await client.put(
        f"/api/v1/documents/{document_id}/pdf/annotated",
        files={"file": ("paper.pdf", b"not a pdf", "application/pdf")},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_pdf_upload"

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        assert artifact.annotated_pdf is None
        assert artifact.annotated_pdf_sha256 is None
        assert artifact.annotation_revision == 0

    accepted = await client.put(
        f"/api/v1/documents/{document_id}/pdf/annotated",
        files={
            "file": (
                "paper.txt",
                one_page_pdf_with_text("Content type is ignored."),
                "text/plain",
            )
        },
    )
    assert accepted.status_code == 200


@pytest.mark.parametrize("source_pdf", [b"", b"not a pdf"])
@pytest.mark.parametrize("method", ["put", "delete"])
async def test_annotated_pdf_mutations_reject_malformed_persisted_source_pdf(
    client,
    session_factory,
    app_factory,
    source_pdf: bytes,
    method: str,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(
        source_pdf=source_pdf,
        annotated_pdf=None,
    )

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        if method == "put":
            await client.put(
                f"/api/v1/documents/{document_id}/pdf/annotated",
                files={
                    "file": (
                        "paper-annotated.pdf",
                        one_page_pdf_with_text("Annotated display copy."),
                        "application/pdf",
                    )
                },
            )
        else:
            await client.delete(f"/api/v1/documents/{document_id}/pdf/annotated")

    message = str(exc_info.value)
    assert f"document_id={document_id}" in message
    assert "source_pdf" in message


async def test_get_document_pdf_returns_404_when_artifact_is_missing(
    client,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        title="Broken Document",
        original_filename="broken.pdf",
    )

    response = await client.get(f"/api/v1/documents/{document_id}/pdf")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_pdf_not_found"


