"""Document selection request and alignment-state HTTP ownership tests."""

from __future__ import annotations

from uuid import uuid4

import pytest

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from doc_processing.selection.alignment import ALIGNMENT_VERSION


@pytest.mark.parametrize(
    "rect",
    [
        {"x0": 1, "y0": 0, "x1": 1, "y1": 10},
        {"x0": 0, "y0": 5, "x1": 10, "y1": 5},
        {"x0": True, "y0": 0, "x1": 10, "y1": 5},
    ],
)
async def test_selection_resolve_rejects_invalid_rectangles_at_request_boundary(
    client,
    rect: dict[str, object],
) -> None:
    response = await client.post(
        f"/api/v1/documents/{uuid4()}/selection/resolve",
        json={
            "pages": [{"page_index": 0, "rects": [rect]}],
            "text": "Selected text.",
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "page",
    [
        {"page_index": "0", "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}]},
        {"page_index": 0.0, "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}]},
        {"page_index": True, "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}]},
        {"page_index": 0, "rects": [{"x0": "0", "y0": 0, "x1": 10, "y1": 5}]},
    ],
)
async def test_selection_resolve_rejects_coerced_numeric_values_at_request_boundary(
    client,
    page: dict[str, object],
) -> None:
    response = await client.post(
        f"/api/v1/documents/{uuid4()}/selection/resolve",
        json={"pages": [page], "text": "Selected text."},
    )

    assert response.status_code == 422


async def test_selection_resolve_returns_alignment_unavailable_for_stale_cache(
    client,
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_alignment_ready_document(
        title="Ready Document",
        original_filename="ready.pdf",
        markdown_text="Mapped markdown.",
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        stale_generation_id = uuid4()
        assert stale_generation_id != document.pipeline_generation_id
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=ALIGNMENT_VERSION,
                pipeline_generation_id=stale_generation_id,
                ocr_revision=artifact.ocr_revision,
                alignment_json={"mappings": []},
            )
        )
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document_id}/selection/resolve",
        json={
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                }
            ],
            "text": "Mapped raw.",
        },
    )

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "document_alignment_unavailable"
    assert error["details"]["requested_page_indices"] == [0]
    assert error["details"]["missing_page_indices"] == []
    assert error["details"]["stale_page_indices"] == [0]

    async with session_factory() as session:
        alignment_page = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 0},
        )
        assert alignment_page is not None
        assert alignment_page.alignment_version == ALIGNMENT_VERSION
        assert alignment_page.pipeline_generation_id == stale_generation_id
        assert alignment_page.alignment_json == {"mappings": []}


async def test_selection_resolve_returns_alignment_unavailable_for_missing_shard(
    client,
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_alignment_ready_document(
        title="Ready Without Alignment",
        original_filename="ready-without-alignment.pdf",
        markdown_text="Mapped markdown.",
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/selection/resolve",
        json={
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                }
            ],
            "text": "Mapped raw.",
        },
    )

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "document_alignment_unavailable"
    assert error["details"]["requested_page_indices"] == [0]
    assert error["details"]["missing_page_indices"] == [0]
    assert error["details"]["stale_page_indices"] == []


async def test_selection_resolve_returns_ocr_not_ready_when_artifact_is_missing(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Missing OCR Artifact",
            original_filename="missing-ocr-artifact.pdf",
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document_id}/selection/resolve",
        json={
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                }
            ],
            "text": "Mapped raw.",
        },
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_ocr_not_ready"


@pytest.mark.parametrize("ocr_markdown", [None, "", " \n\t"])
async def test_selection_resolve_returns_ocr_not_ready_when_ocr_markdown_is_invalid(
    client,
    session_factory,
    ocr_markdown: str | None,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Invalid OCR Markdown",
            original_filename="invalid-ocr-markdown.pdf",
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                source_pdf=b"pdf",
                ocr_markdown=ocr_markdown,
                ocr_blocks_json=[],
            )
        )
        document_id = document.id
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document_id}/selection/resolve",
        json={
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                }
            ],
            "text": "Mapped raw.",
        },
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_ocr_not_ready"
