from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, TypeVar

from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.text_spans import SpanOverlapIndex, SupportsSpanBounds
from doc_processing.selection.shards import SelectionAlignmentIndex

from .bbox_index import DocumentBboxIndex, block_positions_for_page
from .candidate_lines import candidate_line_groups
from .fragment_span_builder import (
    build_pdf_backed_document_fragment_spans,
    build_text_document_fragment_spans,
)
from .geometry import block_to_pdf_region, required_page_meta_by_index
from .layout_region_config import (
    HIGHLIGHT_THRESHOLDS,
    LINE_ANCHOR_CONTAINED_BONUS,
    LINE_ANCHOR_MAX_SPAN,
    LINE_ANCHOR_OVERLAP_BONUS,
    LINE_ANCHOR_PARTIAL_CONTAINED_BONUS,
    LINE_ANCHOR_SPAN_PENALTY,
    LINE_HIGHLIGHT_THRESHOLDS,
)
from .layout_region_helpers import accepted_score_match
from .layout_region_types import (
    AnchorCandidate,
    CandidateLine,
    DocumentFragmentSpan,
    LineRegion,
    OcrBlockRegion,
    PdfBlockRegion,
    PdfRegion,
    QueryUnit,
    TextDocumentFragmentSpan,
    line_to_region,
    merge_line_regions,
    merge_pdf_block_regions,
)
from doc_processing.markdown.parsing import (
    is_display_math_end,
    is_display_math_start,
    split_sentence_text,
)
from .pdf_line_index import PdfLineIndex, normalize_geometry_match_text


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


def _split_sentence_like_units(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped:
        return []
    if any(token in stripped for token in ("$$", "\\[", "\\]", "\\", "$")):
        return [stripped]
    return split_sentence_text(stripped) or [stripped]


def _split_query_units(text: str) -> list[QueryUnit]:
    """Split query text into geometry-match units while keeping display math intact."""
    if not text.strip():
        return []

    raw_units: list[str] = []
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if not stripped:
            idx += 1
            continue

        if is_display_math_start(stripped):
            block_lines = [stripped]
            idx += 1
            while idx < len(lines):
                block_line = lines[idx].strip()
                if block_line:
                    block_lines.append(block_line)
                if is_display_math_end(lines[idx].strip()):
                    idx += 1
                    break
                idx += 1
            raw_units.append("\n".join(block_lines))
            continue

        raw_units.extend(_split_sentence_like_units(stripped))
        idx += 1

    merged_units: list[QueryUnit] = []
    pending_short: str = ""
    for unit in raw_units:
        combined = f"{pending_short} {unit}".strip() if pending_short else unit
        norm = normalize_geometry_match_text(combined)
        if not norm:
            pending_short = ""
            continue

        token_count = len(norm.split())
        if token_count < 3 and not combined.endswith((".", "!", "?", "$$", "\\]")):
            pending_short = combined
            continue

        merged_units.append(QueryUnit(text=combined, norm=norm))
        pending_short = ""

    if pending_short:
        pending_norm = normalize_geometry_match_text(pending_short)
        if pending_norm:
            if merged_units:
                previous = merged_units.pop()
                combined_text = f"{previous.text} {pending_short}".strip()
                combined_norm = normalize_geometry_match_text(combined_text)
                if combined_norm:
                    merged_units.append(
                        QueryUnit(text=combined_text, norm=combined_norm)
                    )
            else:
                merged_units.append(QueryUnit(text=pending_short, norm=pending_norm))

    return merged_units


def _line_span_match(
    query_norm: str,
    lines: list[CandidateLine],
) -> tuple[dict[str, float], float] | None:
    candidate_norm = " ".join(
        item.line_norm for item in lines if item.line_norm
    ).strip()
    if not candidate_norm:
        return None

    accepted = accepted_score_match(
        query_norm,
        candidate_norm,
        thresholds=LINE_HIGHLIGHT_THRESHOLDS,
    )
    if accepted is None:
        return None

    match_score, _composite = accepted
    spatial_score = sum(item.spatial_score for item in lines) / len(lines)
    return match_score, spatial_score


def _line_anchor_candidates_for_unit(
    query_unit: QueryUnit,
    group: list[CandidateLine],
) -> list[AnchorCandidate]:
    query_token_count = max(1, len(query_unit.norm.split()))
    max_line_span = min(
        LINE_ANCHOR_MAX_SPAN, max(1, query_token_count // 6 + 2), len(group)
    )
    candidates: list[AnchorCandidate] = []

    for start in range(len(group)):
        for span_len in range(1, min(max_line_span, len(group) - start) + 1):
            lines = group[start : start + span_len]
            line_match = _line_span_match(query_unit.norm, lines)
            if line_match is None:
                continue

            match_score, spatial_score = line_match
            contained_line_count = sum(
                1 for item in lines if item.geometry_relation == "contained"
            )
            if contained_line_count == len(lines):
                geometry_bonus = LINE_ANCHOR_CONTAINED_BONUS
            elif contained_line_count > 0:
                geometry_bonus = LINE_ANCHOR_PARTIAL_CONTAINED_BONUS
            else:
                geometry_bonus = LINE_ANCHOR_OVERLAP_BONUS

            anchor_score = (
                0.75 * match_score["composite"]
                + 12.0 * spatial_score
                + geometry_bonus
                - LINE_ANCHOR_SPAN_PENALTY * (span_len - 1)
            )
            candidates.append(
                AnchorCandidate(
                    query_unit_index=-1,
                    start_index=start,
                    end_index=start + span_len - 1,
                    anchor_score=round(anchor_score, 4),
                    match_score=match_score,
                    contained_line_count=contained_line_count,
                    spatial_score=spatial_score,
                )
            )

    candidates.sort(
        key=lambda item: (
            -item.anchor_score,
            -item.match_score["composite"],
            -item.contained_line_count,
            item.end_index - item.start_index,
            item.start_index,
        )
    )
    return candidates


def _sequence_sort_key(
    *,
    anchor_count: int,
    total_score: float,
    contained_anchor_count: int,
    covered_span: int,
) -> tuple[int, float, int, int]:
    return (
        1 if anchor_count >= 2 else 0,
        round(total_score, 4),
        contained_anchor_count,
        covered_span,
    )


def _select_anchor_sequence(
    group: list[CandidateLine], query_units: list[QueryUnit]
) -> list[AnchorCandidate]:
    """Pick monotonic query-to-line anchors inside one contiguous candidate group."""
    if not group or not query_units:
        return []

    candidates_by_unit: list[list[AnchorCandidate]] = []
    for unit_index, query_unit in enumerate(query_units):
        unit_candidates = [
            AnchorCandidate(
                query_unit_index=unit_index,
                start_index=candidate.start_index,
                end_index=candidate.end_index,
                anchor_score=candidate.anchor_score,
                match_score=candidate.match_score,
                contained_line_count=candidate.contained_line_count,
                spatial_score=candidate.spatial_score,
            )
            for candidate in _line_anchor_candidates_for_unit(query_unit, group)
        ]
        candidates_by_unit.append(unit_candidates)

    @lru_cache(maxsize=None)
    def solve(unit_index: int, next_start: int) -> tuple[AnchorCandidate, ...]:
        if unit_index >= len(candidates_by_unit):
            return ()

        best_sequence = solve(unit_index + 1, next_start)
        best_key = _sequence_sort_key(
            anchor_count=len(best_sequence),
            total_score=sum(anchor.anchor_score for anchor in best_sequence),
            contained_anchor_count=sum(
                1 for anchor in best_sequence if anchor.contained_line_count > 0
            ),
            covered_span=(
                best_sequence[-1].end_index - best_sequence[0].start_index + 1
            )
            if best_sequence
            else 0,
        )

        for candidate in candidates_by_unit[unit_index]:
            if candidate.start_index < next_start:
                continue
            suffix = solve(unit_index + 1, candidate.end_index + 1)
            sequence = (candidate,) + suffix
            key = _sequence_sort_key(
                anchor_count=len(sequence),
                total_score=sum(anchor.anchor_score for anchor in sequence),
                contained_anchor_count=sum(
                    1 for anchor in sequence if anchor.contained_line_count > 0
                ),
                covered_span=sequence[-1].end_index - sequence[0].start_index + 1,
            )
            if key > best_key:
                best_sequence = sequence
                best_key = key

        return best_sequence

    return list(solve(0, 0))


def _regions_for_anchor_sequence(
    group: list[CandidateLine],
    anchors: list[AnchorCandidate],
) -> tuple[list[LineRegion], float] | None:
    if not anchors:
        return None

    direct_indices: set[int] = set()
    for anchor in anchors:
        direct_indices.update(range(anchor.start_index, anchor.end_index + 1))

    if len(anchors) >= 2:
        start_index = min(anchor.start_index for anchor in anchors)
        end_index = max(anchor.end_index for anchor in anchors)
        # Multiple anchors imply the intervening rendered lines belong to the
        # same selected passage even when their text did not independently match.
        regions = [
            line_to_region(
                item.line,
                match_mode="direct" if index in direct_indices else "inferred",
                inference_reason=None if index in direct_indices else "anchor_closure",
                geometry_relation=item.geometry_relation,
            )
            for index, item in enumerate(
                group[start_index : end_index + 1], start=start_index
            )
        ]
    else:
        anchor = anchors[0]
        regions = [
            line_to_region(
                item.line,
                match_mode="direct",
                geometry_relation=item.geometry_relation,
            )
            for item in group[anchor.start_index : anchor.end_index + 1]
        ]

    sequence_score = round(sum(anchor.anchor_score for anchor in anchors), 4)
    return regions, sequence_score


def _match_text_to_line_regions_direct(
    text: str,
    pdf_line_index: PdfLineIndex,
    *,
    bbox_regions: Sequence[PdfRegion],
    topk: int,
) -> list[LineRegion]:
    if not bbox_regions:
        return []

    query_norm = normalize_geometry_match_text(text)
    if not query_norm:
        return []

    candidate_groups = candidate_line_groups(pdf_line_index, bbox_regions)
    if not candidate_groups:
        return []

    query_token_count = max(1, len(query_norm.split()))
    max_line_span = min(12, max(2, query_token_count // 6 + 3))
    candidates: list[dict[str, Any]] = []

    for group in candidate_groups:
        size = len(group)
        for start in range(size):
            for span_len in range(1, min(max_line_span, size - start) + 1):
                lines = group[start : start + span_len]
                line_match = _line_span_match(query_norm, lines)
                if line_match is None:
                    continue

                match_score, spatial_score = line_match
                final_score = (
                    0.7 * match_score["composite"]
                    + 30.0 * spatial_score
                    - 1.5 * (len(lines) - 1)
                )
                candidates.append(
                    {
                        "match_score": match_score,
                        "final_score": round(final_score, 4),
                        "regions": [
                            line_to_region(
                                item.line,
                                match_mode="direct",
                                geometry_relation=item.geometry_relation,
                            )
                            for item in lines
                        ],
                    }
                )

    if not candidates:
        return []

    candidates.sort(
        key=lambda item: (
            -item["final_score"],
            -item["match_score"]["composite"],
            -item["match_score"]["token_set_ratio"],
            -item["match_score"]["partial_ratio"],
            len(item["regions"]),
            item["regions"][0]["global_line_index"],
        )
    )
    selected = candidates[: max(1, topk)]
    if not selected:
        return []
    return merge_line_regions(candidate["regions"] for candidate in selected)


def match_text_to_line_regions(
    text: str,
    pdf_line_index: PdfLineIndex,
    *,
    bbox_regions: Sequence[PdfRegion],
    topk: int,
) -> list[LineRegion]:
    """Resolve text to PDF line regions using page geometry before fuzzy text score."""
    if not bbox_regions:
        return []

    query_units = _split_query_units(text)
    if not query_units:
        return []

    candidate_groups = candidate_line_groups(pdf_line_index, bbox_regions)
    if not candidate_groups:
        return []

    anchor_results: list[dict[str, Any]] = []
    for group in candidate_groups:
        anchors = _select_anchor_sequence(group, query_units)
        anchor_regions = _regions_for_anchor_sequence(group, anchors)
        if anchor_regions is None:
            continue
        regions, sequence_score = anchor_regions
        anchor_count = len(anchors)
        anchor_results.append(
            {
                "anchor_count": anchor_count,
                "contained_anchor_count": sum(
                    1 for anchor in anchors if anchor.contained_line_count > 0
                ),
                "sequence_score": sequence_score,
                "covered_span": (
                    max(anchor.end_index for anchor in anchors)
                    - min(anchor.start_index for anchor in anchors)
                    + 1
                    if anchors
                    else 0
                ),
                "regions": regions,
            }
        )

    if anchor_results:
        anchor_results.sort(
            key=lambda item: (
                -(1 if item["anchor_count"] >= 2 else 0),
                -item["sequence_score"],
                -item["anchor_count"],
                -item["contained_anchor_count"],
                -item["covered_span"],
                item["regions"][0]["global_line_index"],
            )
        )
        selected = anchor_results[: max(1, topk)]
        if selected:
            return merge_line_regions(candidate["regions"] for candidate in selected)

    return _match_text_to_line_regions_direct(
        text,
        pdf_line_index,
        bbox_regions=bbox_regions,
        topk=topk,
    )


def match_text_to_regions(
    text: str,
    bbox_index: DocumentBboxIndex | None,
    *,
    max_block_span: int,
    topk: int,
    page_meta: dict[int, dict[str, float]],
) -> list[PdfBlockRegion]:
    if bbox_index is None or not page_meta:
        return []

    query_norm = normalize_statement_text(text)
    if not query_norm:
        return []

    blocks = bbox_index["blocks"]
    candidates: list[dict[str, Any]] = []

    page_to_blocks = bbox_index["page_to_blocks"]
    for page_index in page_to_blocks:
        block_indices = block_positions_for_page(bbox_index, page_index)
        size = len(block_indices)
        for start in range(size):
            for span_len in range(1, max_block_span + 1):
                end = start + span_len
                if end > size:
                    break

                span = block_indices[start:end]
                span_text = "\n".join(blocks[idx]["content"] for idx in span)
                candidate_norm = normalize_statement_text(span_text)
                if not candidate_norm:
                    continue

                accepted = accepted_score_match(
                    query_norm,
                    candidate_norm,
                    thresholds=HIGHLIGHT_THRESHOLDS,
                )
                if accepted is None:
                    continue
                match_score, _composite = accepted

                regions = [
                    region
                    for idx in span
                    if (region := block_to_pdf_region(blocks[idx], page_meta))
                    is not None
                ]
                if len(regions) != len(span):
                    continue

                candidates.append(
                    {
                        "page_index": page_index,
                        "match_score": match_score,
                        "regions": regions,
                    }
                )

    candidates.sort(
        key=lambda item: (
            -item["match_score"]["composite"],
            -item["match_score"]["token_set_ratio"],
            -item["match_score"]["partial_ratio"],
            item["regions"][0]["global_block_index"],
        )
    )
    selected = candidates[: max(1, topk)]
    if not selected:
        return []
    return selected[0]["regions"]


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
        _aligned_pdf_regions, aligned_line_regions = self._aligned_regions_for_span(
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
