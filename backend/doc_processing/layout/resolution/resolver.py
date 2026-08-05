"""Stateful Markdown span-to-layout region resolvers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeVar

from doc_processing.selection.shards import SelectionAlignmentIndex
from doc_processing.text_spans import SpanOverlapIndex, SupportsSpanBounds

from ..alignment.fragment_span_builder import (
    build_pdf_backed_document_fragment_spans,
    build_text_document_fragment_spans,
)
from ..artifacts.bbox_index import DocumentBboxIndex
from ..artifacts.pdf_line_index import PdfLineIndex
from ..geometry import required_page_meta_by_index
from ..layout_region_types import (
    DocumentFragmentSpan,
    LineRegion,
    OcrBlockRegion,
    PdfBlockRegion,
    PdfRegion,
    TextDocumentFragmentSpan,
    line_to_region,
    merge_line_regions,
    merge_pdf_block_regions,
)
from .matching import match_text_to_line_regions, match_text_to_regions


class LayoutModeError(ValueError):
    """Requested PDF-backed layout behavior from a text-only layout context."""


_SpanT = TypeVar("_SpanT", bound=SupportsSpanBounds)


def _build_layout_document_fragment_spans(
    document_markdown: str,
    bbox_index: DocumentBboxIndex | None,
    pdf_line_index: PdfLineIndex,
) -> list[DocumentFragmentSpan]:
    return build_pdf_backed_document_fragment_spans(
        document_markdown,
        bbox_index,
        pdf_line_index,
        line_region_matcher=(
            lambda text, bbox_regions: match_text_to_line_regions(
                text,
                pdf_line_index,
                bbox_regions=bbox_regions,
                topk=1,
            )
        ),
    )


def _fragment_spans_for_markdown_span(
    fragment_span_index: SpanOverlapIndex[_SpanT],
    *,
    document_markdown: str,
    start: int | None,
    end: int | None,
) -> list[_SpanT]:
    if not (
        isinstance(start, int)
        and isinstance(end, int)
        and 0 <= start < end <= len(document_markdown)
    ):
        return []
    overlapping_fragments: list[_SpanT] = []
    for fragment in fragment_span_index.overlapping(start, end):
        if isinstance(fragment, DocumentFragmentSpan):
            occurrence = fragment.occurrence_core
            if occurrence is not None and not (
                occurrence.start < end and start < occurrence.end
            ):
                continue
        overlapping_fragments.append(fragment)
    return overlapping_fragments


@dataclass(frozen=True, slots=True)
class ResolvedLayoutSpanRegions:
    pdf_regions: tuple[PdfRegion, ...]
    line_regions: tuple[LineRegion, ...]
    pdf_region_source: Literal["alignment", "ocr_block", "statement_highlight"] | None


def _merge_ocr_block_regions(
    region_groups: Sequence[Sequence[OcrBlockRegion]],
) -> list[OcrBlockRegion]:
    seen: set[tuple[int, int, int]] = set()
    merged: list[OcrBlockRegion] = []

    for region_group in region_groups:
        for region in region_group:
            key = (
                region["page_index"],
                region["block_index"],
                region["global_block_index"],
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(region)

    merged.sort(
        key=lambda region: (
            region["page_index"],
            region["global_block_index"],
            region["block_index"],
        )
    )
    return merged


class LayoutRegionResolver:
    def __init__(
        self,
        *,
        document_markdown: str,
        bbox_index: DocumentBboxIndex | None,
        pdf_line_index: PdfLineIndex,
        alignment_index: SelectionAlignmentIndex | None = None,
    ) -> None:
        if pdf_line_index is None:
            raise LayoutModeError("PDF-backed layout requires a PDF line index.")
        self.document_markdown = document_markdown
        self.pdf_line_index = pdf_line_index
        self._pdf_lines_by_global_index = {
            line.global_line_index: line for line in pdf_line_index.lines
        }
        self._pdf_lines_by_local_index = {
            (line.page_index, line.block_index, line.line_index): line
            for line in pdf_line_index.lines
        }
        self.bbox_index: DocumentBboxIndex | None = bbox_index
        self.alignment_index = alignment_index
        self.pdf_page_meta = required_page_meta_by_index(pdf_line_index)
        self.document_fragment_spans: list[DocumentFragmentSpan] = (
            []
            if alignment_index is not None
            else _build_layout_document_fragment_spans(
                document_markdown,
                self.bbox_index,
                pdf_line_index,
            )
        )
        self.fragment_span_index = SpanOverlapIndex.build(self.document_fragment_spans)

    def _resolved_fallback_line_regions(
        self,
        regions: Sequence[LineRegion],
    ) -> list[LineRegion]:
        """Fill persisted line identities from the canonical PDF line index."""

        output: list[LineRegion] = []
        for region in regions:
            page_index = region.get("page_index")
            if not isinstance(page_index, int) or isinstance(page_index, bool):
                continue
            if "bbox_2d" in region:
                output.append(region)
                continue
            line = None
            global_line_index = region.get("global_line_index")
            if global_line_index is not None:
                line = self._pdf_lines_by_global_index.get(global_line_index)
            elif "block_index" in region and "line_index" in region:
                line = self._pdf_lines_by_local_index.get(
                    (
                        page_index,
                        region["block_index"],
                        region["line_index"],
                    )
                )
            if line is not None and line.page_index == page_index:
                output.append(line_to_region(line, geometry_relation="line_region"))
        return merge_line_regions([output])

    def regions_for_text(
        self,
        text: str,
        *,
        max_block_span: int,
        topk: int,
    ) -> list[PdfBlockRegion]:
        return match_text_to_regions(
            text,
            self.bbox_index,
            max_block_span=max_block_span,
            topk=topk,
            page_meta=self.pdf_page_meta,
        )

    def regions_for_span(
        self,
        start: int | None,
        end: int | None,
        *,
        fallback_text: str = "",
        max_block_span: int,
        topk: int,
    ) -> list[PdfRegion]:
        aligned_pdf_regions, _aligned_line_regions = self._aligned_regions_for_span(
            start,
            end,
        )
        if aligned_pdf_regions:
            return list(aligned_pdf_regions)
        overlapping_fragments = _fragment_spans_for_markdown_span(
            self.fragment_span_index,
            document_markdown=self.document_markdown,
            start=start,
            end=end,
        )
        pdf_regions, _fallback_text = self._pdf_regions_from_fragments(
            overlapping_fragments,
            start=start,
            end=end,
            fallback_text=fallback_text,
            max_block_span=max_block_span,
            topk=topk,
        )
        return pdf_regions

    def _aligned_regions_for_span(
        self,
        start: int | None,
        end: int | None,
    ) -> tuple[tuple[PdfRegion, ...], tuple[LineRegion, ...]]:
        if self.alignment_index is None or not (
            isinstance(start, int)
            and not isinstance(start, bool)
            and isinstance(end, int)
            and not isinstance(end, bool)
            and 0 <= start < end <= len(self.document_markdown)
        ):
            return (), ()
        return self.alignment_index.regions_for_markdown_span(start, end)

    def _pdf_regions_from_fragments(
        self,
        overlapping_fragments: Sequence[DocumentFragmentSpan],
        *,
        start: int | None,
        end: int | None,
        fallback_text: str,
        max_block_span: int,
        topk: int,
    ) -> tuple[list[PdfRegion], str]:
        valid_span = (
            isinstance(start, int)
            and isinstance(end, int)
            and 0 <= start < end <= len(self.document_markdown)
        )
        if valid_span and not fallback_text:
            fallback_text = self.document_markdown[start:end]

        if overlapping_fragments:
            overlapping = [
                fragment.pdf_block_region
                for fragment in overlapping_fragments
                if fragment.pdf_block_region is not None
            ]
            if overlapping:
                pdf_regions: list[PdfRegion] = list(
                    merge_pdf_block_regions([overlapping])
                )
                return pdf_regions, fallback_text

        if not fallback_text:
            return [], fallback_text

        matched_regions: list[PdfRegion] = list(
            self.regions_for_text(
                fallback_text,
                max_block_span=max_block_span,
                topk=topk,
            )
        )
        return matched_regions, fallback_text

    def resolve_regions_for_span(
        self,
        start: int | None,
        end: int | None,
        *,
        fallback_text: str = "",
        max_block_span: int,
        topk: int,
        fallback_pdf_regions: Sequence[PdfRegion] = (),
        fallback_line_regions: Sequence[LineRegion] = (),
    ) -> ResolvedLayoutSpanRegions:
        aligned_pdf_regions, aligned_line_regions = self._aligned_regions_for_span(
            start,
            end,
        )
        if aligned_pdf_regions or aligned_line_regions:
            return ResolvedLayoutSpanRegions(
                pdf_regions=aligned_pdf_regions,
                line_regions=aligned_line_regions,
                pdf_region_source="alignment",
            )

        overlapping_fragments = _fragment_spans_for_markdown_span(
            self.fragment_span_index,
            document_markdown=self.document_markdown,
            start=start,
            end=end,
        )
        pdf_regions, fallback_text = self._pdf_regions_from_fragments(
            overlapping_fragments,
            start=start,
            end=end,
            fallback_text=fallback_text,
            max_block_span=max_block_span,
            topk=topk,
        )
        pdf_region_source: (
            Literal["alignment", "ocr_block", "statement_highlight"] | None
        ) = "ocr_block" if pdf_regions else None
        if not pdf_regions and fallback_pdf_regions:
            pdf_regions = list(fallback_pdf_regions)
            pdf_region_source = "statement_highlight"

        line_regions = merge_line_regions(
            fragment.line_regions
            for fragment in overlapping_fragments
            if fragment.line_regions
        )
        if not line_regions and fallback_line_regions:
            line_regions = self._resolved_fallback_line_regions(fallback_line_regions)
        if not line_regions and pdf_regions and fallback_text:
            line_regions = match_text_to_line_regions(
                fallback_text,
                self.pdf_line_index,
                bbox_regions=pdf_regions,
                topk=topk,
            )
        return ResolvedLayoutSpanRegions(
            pdf_regions=tuple(pdf_regions),
            line_regions=tuple(line_regions),
            pdf_region_source=pdf_region_source,
        )

    def line_regions_for_span(
        self,
        start: int | None,
        end: int | None,
        *,
        fallback_text: str = "",
        bbox_regions: Sequence[PdfRegion] | None = None,
        topk: int = 1,
    ) -> list[LineRegion]:
        aligned_pdf_regions, aligned_line_regions = self._aligned_regions_for_span(
            start,
            end,
        )
        if aligned_line_regions:
            return list(aligned_line_regions)
        overlapping_fragments = _fragment_spans_for_markdown_span(
            self.fragment_span_index,
            document_markdown=self.document_markdown,
            start=start,
            end=end,
        )
        if overlapping_fragments:
            overlapping_line_regions = merge_line_regions(
                fragment.line_regions
                for fragment in overlapping_fragments
                if fragment.line_regions
            )
            if overlapping_line_regions:
                return overlapping_line_regions

        if bbox_regions is None:
            if aligned_pdf_regions:
                bbox_regions = aligned_pdf_regions
            else:
                bbox_regions, fallback_text = self._pdf_regions_from_fragments(
                    overlapping_fragments,
                    start=start,
                    end=end,
                    fallback_text=fallback_text,
                    max_block_span=1,
                    topk=1,
                )

        if not bbox_regions:
            return []

        if not fallback_text and isinstance(start, int) and isinstance(end, int):
            if 0 <= start < end <= len(self.document_markdown):
                fallback_text = self.document_markdown[start:end]

        if not fallback_text:
            return []

        return match_text_to_line_regions(
            fallback_text,
            self.pdf_line_index,
            bbox_regions=bbox_regions,
            topk=topk,
        )


class TextLayoutRegionResolver:
    def __init__(
        self,
        *,
        document_markdown: str,
        bbox_index: DocumentBboxIndex | None,
    ) -> None:
        self.document_markdown = document_markdown
        self.bbox_index: DocumentBboxIndex | None = bbox_index
        self.document_fragment_spans: list[TextDocumentFragmentSpan]
        self.document_fragment_spans = build_text_document_fragment_spans(
            document_markdown,
            self.bbox_index,
        )
        self.fragment_span_index = SpanOverlapIndex.build(self.document_fragment_spans)

    def ocr_regions_for_span(
        self,
        start: int | None,
        end: int | None,
    ) -> list[OcrBlockRegion]:
        overlapping_fragments = _fragment_spans_for_markdown_span(
            self.fragment_span_index,
            document_markdown=self.document_markdown,
            start=start,
            end=end,
        )
        return _merge_ocr_block_regions(
            [[fragment.ocr_block_region for fragment in overlapping_fragments]]
        )
