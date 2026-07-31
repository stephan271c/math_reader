"""Document selection request and alignment-state HTTP ownership tests."""

from __future__ import annotations

from uuid import uuid4

import pytest

from app.documents.alignment.service import AlignmentIndexService
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from doc_processing.layout.alignment.alignment_policy import (
    ALIGNMENT_NORMALIZATION_PROFILE_ID,
    ALIGNMENT_POLICY_ID,
    ALIGNMENT_POLICY_IMPLEMENTATION_VERSION,
    ALIGNMENT_POLICY_PROVENANCE_VERSION,
)
from doc_processing.layout.artifacts.pdf_line_index import PDF_LINE_INDEX_VERSION
from doc_processing.selection.alignment import (
    ALIGNMENT_SHARD_VERSION,
    ALIGNMENT_VERSION,
)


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
    monkeypatch,
) -> None:
    document_id = await app_factory.create_alignment_ready_document(
        title="Ready Document",
        original_filename="ready.pdf",
        markdown_text="Mapped markdown.",
    )
    async with session_factory() as session:
        stale_source_hashes = {
            "ocr_markdown_sha256": "0" * 64,
            "ocr_blocks_sha256": "2" * 64,
            "source_pdf_sha256": "3" * 64,
        }
        stale_alignment_json = {
            "version": ALIGNMENT_SHARD_VERSION,
            "source_alignment_version": ALIGNMENT_VERSION,
            "document_id": str(document_id),
            "page_index": 0,
            "source_hashes": stale_source_hashes,
            "lines": [
                {
                    "global_line_index": 0,
                    "page_index": 0,
                    "block_index": 2,
                    "line_index": 0,
                    "bbox_2d": [0, 0, 100, 20],
                    "text": "Stale mapped raw.",
                    "markdown_fragments": [
                        {"markdown_offsets": {"start": 0, "end": 16}}
                    ],
                }
            ],
            "build_summary": {
                "line_count": 1,
                "mapped_line_count": 1,
            },
        }
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=ALIGNMENT_VERSION,
                source_ocr_markdown_sha256=stale_source_hashes["ocr_markdown_sha256"],
                source_ocr_blocks_sha256=stale_source_hashes["ocr_blocks_sha256"],
                source_pdf_sha256=stale_source_hashes["source_pdf_sha256"],
                pdf_line_count=1,
                mapped_line_count=1,
                markdown_start_offset=0,
                markdown_end_offset=16,
                markdown_start_line=1,
                markdown_end_line=1,
                confidence="high",
                alignment_json=stale_alignment_json,
            )
        )
        await session.commit()

    async def fail_alignment_build_or_replace(*args, **kwargs):
        del args, kwargs
        raise AssertionError("selection resolve should not build or replace alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_from_source",
        fail_alignment_build_or_replace,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_for_document",
        fail_alignment_build_or_replace,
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
    assert error["details"]["missing_page_indices"] == []
    assert error["details"]["stale_page_indices"] == [0]

    async with session_factory() as session:
        alignment_page = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 0},
        )
        assert alignment_page is not None
        assert alignment_page.alignment_version == ALIGNMENT_VERSION
        assert alignment_page.source_ocr_markdown_sha256 == "0" * 64
        assert alignment_page.source_ocr_blocks_sha256 == "2" * 64
        assert alignment_page.source_pdf_sha256 == "3" * 64
        assert alignment_page.pdf_line_count == 1
        assert alignment_page.mapped_line_count == 1
        assert alignment_page.markdown_start_offset == 0
        assert alignment_page.markdown_end_offset == 16
        assert alignment_page.markdown_start_line == 1
        assert alignment_page.markdown_end_line == 1
        assert alignment_page.confidence == "high"
        assert alignment_page.alignment_json == stale_alignment_json


async def test_selection_resolve_returns_alignment_unavailable_for_missing_shard(
    client,
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_alignment_ready_document(
        title="Ready Without Alignment",
        original_filename="ready-without-alignment.pdf",
        markdown_text="Mapped markdown.",
    )

    async def fail_alignment_build_or_replace(*args, **kwargs):
        del args, kwargs
        raise AssertionError("selection resolve should not build or replace alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_from_source",
        fail_alignment_build_or_replace,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_for_document",
        fail_alignment_build_or_replace,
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


async def test_selection_resolve_returns_alignment_unavailable_for_partial_shards(
    client,
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_alignment_ready_document(
        title="Partially Aligned Document",
        original_filename="partially-aligned.pdf",
        markdown_text="Mapped markdown.",
    )
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        current_alignment_json = {
            "version": ALIGNMENT_SHARD_VERSION,
            "source_alignment_version": ALIGNMENT_VERSION,
            "alignment_policy_id": ALIGNMENT_POLICY_ID,
            "alignment_policy_provenance_version": ALIGNMENT_POLICY_PROVENANCE_VERSION,
            "alignment_policy_implementation_version": ALIGNMENT_POLICY_IMPLEMENTATION_VERSION,
            "normalization_profile_id": ALIGNMENT_NORMALIZATION_PROFILE_ID,
            "pdf_line_index_version": PDF_LINE_INDEX_VERSION,
            "document_id": str(document_id),
            "page_index": 0,
            "source_hashes": {
                "ocr_markdown_sha256": artifact.ocr_markdown_sha256,
                "ocr_blocks_sha256": artifact.ocr_blocks_sha256,
                "source_pdf_sha256": artifact.source_pdf_sha256,
            },
            "page": {"page_index": 0, "width": 360.0, "height": 400.0},
            "lines": [],
            "build_summary": {
                "line_count": 0,
                "mapped_line_count": 0,
            },
        }
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=ALIGNMENT_VERSION,
                source_ocr_markdown_sha256=artifact.ocr_markdown_sha256,
                source_ocr_blocks_sha256=artifact.ocr_blocks_sha256,
                source_pdf_sha256=artifact.source_pdf_sha256,
                pdf_line_count=0,
                mapped_line_count=0,
                alignment_json=current_alignment_json,
            )
        )
        await session.commit()

    async def fail_alignment_build_or_replace(*args, **kwargs):
        del args, kwargs
        raise AssertionError("selection resolve should not build or replace alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_from_source",
        fail_alignment_build_or_replace,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_for_document",
        fail_alignment_build_or_replace,
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/selection/resolve",
        json={
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                },
                {
                    "page_index": 1,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                },
            ],
            "text": "Mapped raw.",
        },
    )

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "document_alignment_unavailable"
    assert error["details"]["requested_page_indices"] == [0, 1]
    assert error["details"]["missing_page_indices"] == [1]
    assert error["details"]["stale_page_indices"] == []


async def test_selection_resolve_returns_ocr_not_ready_when_artifact_is_missing(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Missing OCR Artifact",
            original_filename="missing-ocr-artifact.pdf",
            file_size=8,
            checksum_sha256="4" * 64,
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
            file_size=8,
            checksum_sha256="5" * 64,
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
                ocr_markdown_sha256=None,
                ocr_blocks_sha256="6" * 64,
                source_pdf_sha256="7" * 64,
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
