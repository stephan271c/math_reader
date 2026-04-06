from __future__ import annotations

from uuid import uuid4

from app.models.document import Document, DocumentArtifact
from app.models.enums import DocumentStatus
from app.schemas.selection import SelectionRunRequest
from app.services.selection_resolution import SelectionResolutionService


def test_selection_resolution_matches_ocr_artifacts() -> None:
    document = Document(
        id=uuid4(),
        title="Doc",
        original_filename="doc.pdf",
        content_type="application/pdf",
        file_size=10,
        checksum_sha256="a" * 64,
        status=DocumentStatus.ocr_ready,
    )
    artifact = DocumentArtifact(
        document_id=document.id,
        ocr_markdown="Introduction\n\nImportant theorem statement appears here.\n\nConclusion",
        ocr_blocks_json={
            "pages": [
                [
                    {
                        "index": 7,
                        "bbox_2d": [0, 0, 100, 20],
                        "content": "Important theorem statement appears here.",
                    }
                ]
            ]
        },
    )
    document.artifact = artifact

    selection = SelectionRunRequest(
        document_id=document.id,
        pages=[{"page_index": 0, "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}]}],
        text="Important theorem statement appears here.",
    )
    result = SelectionResolutionService().resolve(document=document, selection=selection)
    assert result["matched_block_indices"] == [7]
    assert result["matched_page_index"] == 0
    assert result["matched_page_indices"] == [0]
    assert "Important theorem statement appears here." in result["snippet"]


def test_selection_resolution_scores_across_multiple_pages() -> None:
    document = Document(
        id=uuid4(),
        title="Doc",
        original_filename="doc.pdf",
        content_type="application/pdf",
        file_size=10,
        checksum_sha256="a" * 64,
        status=DocumentStatus.ocr_ready,
    )
    artifact = DocumentArtifact(
        document_id=document.id,
        ocr_markdown=(
            "Page one has introductory text.\n\n"
            "Page two contains a crucial multiline theorem statement.\n\n"
            "Page three contains a concluding corollary."
        ),
        ocr_blocks_json={
            "pages": [
                [{"index": 1, "bbox_2d": [0, 0, 100, 20], "content": "introductory text"}],
                [{"index": 9, "bbox_2d": [10, 10, 120, 40], "content": "crucial multiline theorem statement"}],
                [{"index": 14, "bbox_2d": [5, 5, 90, 25], "content": "concluding corollary"}],
            ]
        },
    )
    document.artifact = artifact

    selection = SelectionRunRequest(
        document_id=document.id,
        pages=[
            {"page_index": 1, "rects": [{"x0": 10, "y0": 10, "x1": 120, "y1": 40}]},
            {"page_index": 2, "rects": [{"x0": 5, "y0": 5, "x1": 90, "y1": 25}]},
        ],
        text="crucial multiline theorem statement concluding corollary",
    )

    result = SelectionResolutionService().resolve(document=document, selection=selection)

    assert result["matched_page_index"] == 1
    assert result["matched_page_indices"] == [1, 2]
    assert result["matched_blocks_by_page"] == [
        {"page_index": 1, "block_indices": [9]},
        {"page_index": 2, "block_indices": [14]},
    ]
