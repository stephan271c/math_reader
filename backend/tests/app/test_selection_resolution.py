from __future__ import annotations

from uuid import uuid4

import pymupdf

from app.models.document import Document, DocumentArtifact
from app.models.enums import DocumentStatus
from app.schemas.selection import SelectionRunRequest
from app.services.selection_resolution import SelectionResolutionService
from doc_processing.document_pipeline.pdf_line_index import build_pdf_line_index


def _build_source_pdf(*lines: str) -> tuple[bytes, dict]:
    document = pymupdf.open()
    page = document.new_page(width=360, height=400)
    y = 72.0
    for line in lines:
        page.insert_text((48, y), line, fontsize=12)
        y += 18.0
    pdf_bytes = document.tobytes()
    document.close()

    line_index = build_pdf_line_index(pdf_bytes)
    assert line_index is not None
    return pdf_bytes, line_index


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


def test_selection_resolution_uses_line_matches_to_recover_markdown_offsets() -> None:
    document = Document(
        id=uuid4(),
        title="Doc",
        original_filename="doc.pdf",
        content_type="application/pdf",
        file_size=10,
        checksum_sha256="a" * 64,
        status=DocumentStatus.ocr_ready,
    )
    pdf_bytes, line_index = _build_source_pdf("For every n the sequence converges.")
    pdf_line = line_index["lines"][0]
    markdown = "For every $n > 0$ the sequence converges."
    artifact = DocumentArtifact(
        document_id=document.id,
        source_pdf=pdf_bytes,
        ocr_markdown=markdown,
        ocr_blocks_json={
            "pages": [
                [
                    {
                        "index": 3,
                        "bbox_2d": pdf_line["bbox_2d"],
                        "content": markdown,
                    }
                ]
            ]
        },
    )
    document.artifact = artifact

    selection = SelectionRunRequest(
        document_id=document.id,
        pages=[
            {
                "page_index": 0,
                "rects": [
                    {
                        "x0": pdf_line["bbox_2d"][0],
                        "y0": pdf_line["bbox_2d"][1],
                        "x1": pdf_line["bbox_2d"][2],
                        "y1": pdf_line["bbox_2d"][3],
                    }
                ],
            }
        ],
        text="For every n the sequence converges.",
    )

    result = SelectionResolutionService().resolve(document=document, selection=selection)

    assert result["matched_block_indices"] == [3]
    assert result["source_offsets"] == {"start": 0, "end": len(markdown)}
    assert result["snippet"] == markdown
