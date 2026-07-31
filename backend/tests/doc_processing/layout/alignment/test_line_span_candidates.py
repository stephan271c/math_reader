from __future__ import annotations

from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.layout_region_types import CandidateLine
from doc_processing.layout.alignment.line_span_candidates import (
    line_span_candidates_for_window,
)
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLine,
    normalize_geometry_match_text,
)
from doc_processing.matching.tokens import TokenizedText


def _pdf_line(
    *,
    text: str,
    bbox_2d: list[float] | None = None,
    page_index: int = 0,
    block_index: int = 0,
    line_index: int = 0,
    global_line_index: int = 0,
) -> PdfLine:
    return PdfLine(
        page_index=page_index,
        block_index=block_index,
        line_index=line_index,
        global_line_index=global_line_index,
        bbox_2d=PdfRect.from_bbox(bbox_2d or [0, 0, 100, 20]),
        text=text,
        norm=normalize_geometry_match_text(text),
    )


def test_primary_alignment_finds_compact_pdf_line_span() -> None:
    # Project-owned synthetic prose shaped like space-damaged PDF extraction.
    md = (
        "... every violet glim should make sure it reaches the zero shimmer error. "
        "While more polishing is usually needed"
    )
    token_window = TokenizedText.from_text(
        md, normalize_geometry_match_text
    ).full_window
    line = CandidateLine(
        line=_pdf_line(
            text=". . .everyvioletglimshouldmakesureitreachesthezeroshimmererror.Whilemore",
            bbox_2d=[0, 0, 100, 20],
        ),
        group_index=0,
        line_index_in_group=0,
        spatial_score=1.0,
        geometry_relation="line_region",
    )

    candidates = line_span_candidates_for_window(
        line,
        line_offset=0,
        token_window=token_window,
    )
    compact = next(
        candidate for candidate in candidates if candidate.mode == "compact_full"
    )

    assert {candidate.mode for candidate in candidates} <= {
        "full",
        "compact_full",
        "prefix",
        "suffix",
        "gapped_edge",
        "fuzzy_full",
        "fuzzy_prefix",
        "fuzzy_suffix",
    }
    assert md[compact.raw_start : compact.raw_end].startswith(
        "every violet glim should make sure it reaches the zero shimmer error. While more"
    )
