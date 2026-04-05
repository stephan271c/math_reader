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
        page_index=0,
        rects=[{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
        text="Important theorem statement appears here.",
    )
    result = SelectionResolutionService().resolve(document=document, selection=selection)
    assert result["matched_block_indices"] == [7]
    assert result["matched_page_index"] == 0
    assert "Important theorem statement appears here." in result["snippet"]
