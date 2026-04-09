from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from doc_processing.research_pipeline.s05_postprocess.reference_resolution.equations import (
    build_bbox_index,
)

from .layout_regions import LayoutRegionResolver
from .pdf_line_index import build_pdf_line_index


@dataclass(frozen=True, slots=True)
class DocumentLayoutContext:
    document_id: str
    markdown_text: str
    bbox_index: dict[str, Any] | None
    pdf_line_index: dict[str, Any] | None
    region_resolver: LayoutRegionResolver


def build_document_layout_context(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: dict[str, Any] | list[Any] | None,
    source_pdf: bytes | None,
) -> DocumentLayoutContext:
    bbox_index = build_bbox_index(document_id, ocr_blocks) if ocr_blocks else None
    pdf_line_index = build_pdf_line_index(source_pdf)
    return DocumentLayoutContext(
        document_id=document_id,
        markdown_text=markdown_text,
        bbox_index=bbox_index,
        pdf_line_index=pdf_line_index,
        region_resolver=LayoutRegionResolver(
            document_markdown=markdown_text,
            bbox_index=bbox_index,
            pdf_line_index=pdf_line_index,
        ),
    )
