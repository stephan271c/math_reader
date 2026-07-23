"""Resolve PDF selection geometry to OCR markdown when alignment allows it.

The resolver treats alignment-backed markdown as the preferred source, raw PDF
line text as an explicit fallback, and statement expansion as later
post-processing outside this module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal, TypeGuard

from doc_processing.layout.pdf_line_index import normalize_geometry_match_text
from doc_processing.markdown.parsing import (
    MarkdownSentenceSpan,
    split_markdown_sentences,
)
from doc_processing.selection.raw_edge_policy import (
    RawEdgePolicyResult,
    apply_raw_edge_policy,
)
from doc_processing.selection.shards import (
    AlignmentFragmentReadModel,
    AlignmentLineReadModel,
    SelectionAlignmentIndex,
    parse_alignment_line_read_models,
)

_LINE_OVERLAP_THRESHOLD = 0.15

BaseSelectionResolutionMethod = Literal[
    "alignment",
    "alignment_mixed",
    "raw_pdf_text",
]
SelectionResolutionMethod = Literal[
    "alignment",
    "alignment_mixed",
    "raw_pdf_text",
    "alignment_statement_expanded",
    "alignment_mixed_statement_expanded",
    "raw_pdf_text_statement_expanded",
]
BASE_SELECTION_RESOLUTION_METHODS: tuple[BaseSelectionResolutionMethod, ...] = (
    "alignment",
    "alignment_mixed",
    "raw_pdf_text",
)
SELECTION_RESOLUTION_METHODS: tuple[SelectionResolutionMethod, ...] = (
    "alignment",
    "alignment_mixed",
    "raw_pdf_text",
    "alignment_statement_expanded",
    "alignment_mixed_statement_expanded",
    "raw_pdf_text_statement_expanded",
)


def _is_non_bool_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_non_bool_number(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


class SelectionAlignmentInvariantError(ValueError):
    """Selection alignment data violated the current shard contract."""


class SelectionGeometryError(ValueError):
    """Selection geometry is not a canonical page-to-rect selection."""


@dataclass(frozen=True, slots=True)
class SelectionOffsets:
    """Zero-based half-open OCR markdown span for a resolved selection."""

    start: int | None
    end: int | None

    def __post_init__(self) -> None:
        if self.start is None and self.end is None:
            return
        if not _is_non_bool_int(self.start) or not _is_non_bool_int(self.end):
            raise SelectionAlignmentInvariantError(
                "SelectionOffsets must be empty or contain integer start and end"
            )
        if self.start >= self.end:
            raise SelectionAlignmentInvariantError(
                "SelectionOffsets requires start < end"
            )

    @property
    def has_valid_span(self) -> bool:
        return (
            _is_non_bool_int(self.start)
            and _is_non_bool_int(self.end)
            and self.start < self.end
        )


@dataclass(frozen=True, slots=True)
class SelectionLineRegion:
    """Line metadata returned for selected PDF lines.

    Region coordinates remain in PDF page space and excerpts are diagnostic;
    they are not a replacement for source offsets.
    """

    page_index: int
    block_index: int | None
    line_index: int | None
    global_line_index: int | None
    bbox_2d: tuple[float, float, float, float] | None
    text_excerpt: str
    match_modes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not _is_non_bool_int(self.page_index):
            raise SelectionAlignmentInvariantError(
                "SelectionLineRegion.page_index must be an integer"
            )
        for field_name in ("block_index", "line_index", "global_line_index"):
            value = getattr(self, field_name)
            if value is not None and not _is_non_bool_int(value):
                raise SelectionAlignmentInvariantError(
                    f"SelectionLineRegion.{field_name} must be an integer or None"
                )
        if self.bbox_2d is not None:
            if not isinstance(self.bbox_2d, tuple) or len(self.bbox_2d) != 4:
                raise SelectionAlignmentInvariantError(
                    "SelectionLineRegion.bbox_2d must be a tuple of four finite numbers or None"
                )
            if not all(_is_finite_non_bool_number(item) for item in self.bbox_2d):
                raise SelectionAlignmentInvariantError(
                    "SelectionLineRegion.bbox_2d must be a tuple of four finite numbers or None"
                )
        if not isinstance(self.text_excerpt, str):
            raise SelectionAlignmentInvariantError(
                "SelectionLineRegion.text_excerpt must be a string"
            )
        if not isinstance(self.match_modes, tuple):
            raise SelectionAlignmentInvariantError(
                "SelectionLineRegion.match_modes must be a tuple"
            )
        if not all(isinstance(match_mode, str) for match_mode in self.match_modes):
            raise SelectionAlignmentInvariantError(
                "SelectionLineRegion.match_modes must contain only strings"
            )


@dataclass(frozen=True, slots=True)
class MatchedBlocksByPage:
    page_index: int
    block_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SelectionResolutionDebugMetrics:
    """Observable policy decisions made during selection resolution."""

    resolution_method: SelectionResolutionMethod
    final_resolution_method: SelectionResolutionMethod
    text_match_score: float
    raw_text_length: int
    resolved_text_length: int
    selected_line_count: int
    mapped_line_count: int
    raw_line_count: int
    selected_page_indices: tuple[int, ...]
    preserved_raw_edges: bool
    fell_back_to_raw: bool
    partial_line_expanded: bool
    partial_line_expansion_count: int
    has_source_offsets: bool
    statement_expanded: bool = False


@dataclass(frozen=True, slots=True)
class SelectionResolutionResult:
    """Resolved selection payload returned to application layers."""

    text: str
    raw_pdf_text: str
    sentence_indices: tuple[int, ...]
    source_offsets: SelectionOffsets
    matched_page_indices: tuple[int, ...]
    line_regions: tuple[SelectionLineRegion, ...]
    matched_blocks_by_page: tuple[MatchedBlocksByPage, ...]
    text_match_score: float
    resolution_method: SelectionResolutionMethod
    debug_metrics: SelectionResolutionDebugMetrics


@dataclass(frozen=True, slots=True)
class SelectionRectGeometry:
    """Canonical selection rectangle in PDF page coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        coordinates = (self.x0, self.y0, self.x1, self.y1)
        if not all(_is_finite_non_bool_number(value) for value in coordinates):
            raise SelectionGeometryError(
                "SelectionRectGeometry coordinates must be finite numbers"
            )
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise SelectionGeometryError(
                "SelectionRectGeometry requires x0 < x1 and y0 < y1"
            )

    @property
    def as_tuple(self) -> tuple[float, float, float, float]:
        return self.x0, self.y0, self.x1, self.y1


_SelectionRect = SelectionRectGeometry


@dataclass(frozen=True, slots=True)
class SelectionPageGeometry:
    """Selection rectangles grouped under one zero-based PDF page index."""

    page_index: int
    rects: tuple[SelectionRectGeometry, ...]

    def __post_init__(self) -> None:
        if not _is_non_bool_int(self.page_index):
            raise SelectionGeometryError(
                "SelectionPageGeometry.page_index must be an integer"
            )
        if self.page_index < 0:
            raise SelectionGeometryError(
                "SelectionPageGeometry.page_index must be non-negative"
            )
        if not isinstance(self.rects, tuple) or not self.rects:
            raise SelectionGeometryError(
                "SelectionPageGeometry.rects must be a non-empty tuple"
            )
        if not all(isinstance(rect, SelectionRectGeometry) for rect in self.rects):
            raise SelectionGeometryError(
                "SelectionPageGeometry.rects must contain SelectionRectGeometry"
            )


@dataclass(frozen=True, slots=True)
class SelectionGeometry:
    """Canonical user selection grouped by page without duplicate entries."""

    pages: tuple[SelectionPageGeometry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.pages, tuple) or not self.pages:
            raise SelectionGeometryError(
                "SelectionGeometry.pages must be a non-empty tuple"
            )
        seen_page_indices: set[int] = set()
        for page in self.pages:
            if not isinstance(page, SelectionPageGeometry):
                raise SelectionGeometryError(
                    "SelectionGeometry.pages must contain SelectionPageGeometry"
                )
            if page.page_index in seen_page_indices:
                raise SelectionGeometryError(
                    f"SelectionGeometry rejects duplicate page_index {page.page_index}"
                )
            seen_page_indices.add(page.page_index)

    @classmethod
    def from_pages(cls, pages: Sequence[SelectionPageGeometry]) -> "SelectionGeometry":
        return cls(pages=tuple(pages))

    @property
    def page_indices(self) -> set[int]:
        return {page.page_index for page in self.pages}

    @property
    def rects_by_page(self) -> Mapping[int, tuple[_SelectionRect, ...]]:
        return {page.page_index: page.rects for page in self.pages}


@dataclass(frozen=True, slots=True)
class _MarkdownSpanForGroup:
    start: int
    end: int
    first_mapped_index: int
    last_mapped_index: int
    bounded_fragments: tuple[AlignmentFragmentReadModel, ...]


@dataclass(frozen=True, slots=True)
class _ResolvedSelectionParts:
    text: str
    sentence_indices: tuple[int, ...]
    source_offsets: SelectionOffsets
    matched_page_indices: tuple[int, ...]
    line_regions: tuple[SelectionLineRegion, ...]
    matched_blocks_by_page: tuple[MatchedBlocksByPage, ...]
    mapped_line_count: int
    raw_line_count: int
    partial_line_expanded: bool
    partial_line_expansion_count: int


class _PartsAccumulator:
    def __init__(self, sentence_spans: Sequence[MarkdownSentenceSpan]) -> None:
        self.text_parts: list[str] = []
        self.line_regions: list[SelectionLineRegion] = []
        self.page_indices: set[int] = set()
        self.blocks_by_page: dict[int, set[int]] = {}
        self.source_starts: list[int] = []
        self.source_ends: list[int] = []
        self.sentence_indices: list[int] = []
        self.sentence_seen: set[int] = set()
        self.mapped_line_count = 0
        self.raw_line_count = 0
        self.partial_line_expanded = False
        self.partial_line_expansion_count = 0
        self.sentence_spans = sentence_spans

    def add_line_metadata(self, line: AlignmentLineReadModel) -> None:
        self.page_indices.add(line.page_index)
        self.blocks_by_page.setdefault(line.page_index, set()).add(line.block_index)
        self.line_regions.append(
            SelectionLineRegion(
                page_index=line.page_index,
                block_index=line.block_index,
                line_index=line.line_index,
                global_line_index=line.global_line_index,
                bbox_2d=line.bbox_2d,
                text_excerpt=line.text_excerpt[:220],
                match_modes=line.match_modes,
            )
        )

    def add_fragment_metadata(
        self, fragments: tuple[AlignmentFragmentReadModel, ...]
    ) -> None:
        for fragment in fragments:
            offsets = _fragment_offsets(fragment)
            if offsets is not None:
                start, end = offsets
                self.source_starts.append(start)
                self.source_ends.append(end)
                if self.sentence_spans:
                    self._add_sentence_indices(
                        _sentence_indices_for_span(self.sentence_spans, start, end)
                    )
                    continue
            self._add_sentence_indices(fragment.sentence_indices)

    def _add_sentence_indices(self, sentence_ids: tuple[int, ...] | list[int]) -> None:
        for sentence_id in sentence_ids:
            if sentence_id not in self.sentence_seen:
                self.sentence_seen.add(sentence_id)
                self.sentence_indices.append(sentence_id)

    def freeze(self) -> _ResolvedSelectionParts:
        source_offsets = SelectionOffsets(
            start=min(self.source_starts, default=None),
            end=max(self.source_ends, default=None),
        )
        matched_blocks = tuple(
            MatchedBlocksByPage(
                page_index=page_index,
                block_indices=tuple(sorted(blocks)),
            )
            for page_index, blocks in sorted(self.blocks_by_page.items())
        )
        return _ResolvedSelectionParts(
            text=_join_selection_parts(self.text_parts),
            sentence_indices=tuple(self.sentence_indices),
            source_offsets=source_offsets,
            matched_page_indices=tuple(sorted(self.page_indices)),
            line_regions=tuple(self.line_regions),
            matched_blocks_by_page=matched_blocks,
            mapped_line_count=self.mapped_line_count,
            raw_line_count=self.raw_line_count,
            partial_line_expanded=self.partial_line_expanded,
            partial_line_expansion_count=self.partial_line_expansion_count,
        )


def _join_selection_parts(parts: list[str]) -> str:
    return " ".join(part.strip() for part in parts if part.strip())


def _compact_normalized_text(value: str) -> str:
    return normalize_geometry_match_text(value).replace(" ", "")


# ---------------------------------------------------------------------------
# Selection geometry and alignment-shard parsing
# ---------------------------------------------------------------------------


def _rect_overlap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    intersection = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((ax1 - ax0) * (ay1 - ay0), 1e-6)
    area_b = max((bx1 - bx0) * (by1 - by0), 1e-6)
    return intersection / min(area_a, area_b)


def _center_inside_rect(
    line_bbox: list[float],
    sel_rect: tuple[float, float, float, float],
) -> bool:
    if not line_bbox or len(line_bbox) != 4:
        return False
    cx = (line_bbox[0] + line_bbox[2]) / 2.0
    cy = (line_bbox[1] + line_bbox[3]) / 2.0
    return sel_rect[0] <= cx <= sel_rect[2] and sel_rect[1] <= cy <= sel_rect[3]


def _line_overlap_ratio(
    line_bbox: list[float],
    sel_rect: tuple[float, float, float, float],
) -> float:
    if not line_bbox or len(line_bbox) != 4:
        return 0.0
    return _rect_overlap(
        (line_bbox[0], line_bbox[1], line_bbox[2], line_bbox[3]),
        sel_rect,
    )


# ---------------------------------------------------------------------------
# Runtime alignment resolution pipeline
# ---------------------------------------------------------------------------


def resolve_from_alignment_index(
    *,
    alignment: Mapping[str, Any] | SelectionAlignmentIndex,
    pages: SelectionGeometry,
    raw_text: str,
    markdown_text: str | None = None,
    sentence_spans: Sequence[MarkdownSentenceSpan] | None = None,
) -> SelectionResolutionResult | None:
    """Resolve selection geometry through cached page-shard line records.

    Runtime flow:
    1. parse page rects and shard line records;
    2. select aligned lines by rectangle geometry;
    3. assemble mapped markdown fragments with raw PDF fallback lines;
    4. preserve reliable raw selection edges or fall back to raw text;
    5. classify the base resolution method and attach debug metrics.
    """
    if not isinstance(pages, SelectionGeometry):
        raise SelectionGeometryError(
            "resolve_from_alignment_index requires SelectionGeometry"
        )

    lines = _resolver_alignment_lines(alignment, markdown_text=markdown_text)
    if not lines:
        return None

    page_rects = pages.rects_by_page
    resolved_sentence_spans = (
        sentence_spans
        if sentence_spans is not None
        else split_markdown_sentences(markdown_text)
        if markdown_text
        else ()
    )
    selected_lines = _select_alignment_lines(lines, page_rects)
    if not selected_lines:
        return None

    resolved_parts = _resolve_selection_parts(
        selected_lines=selected_lines,
        raw_text=raw_text,
        markdown_text=markdown_text,
        sentence_spans=resolved_sentence_spans,
    )
    if not resolved_parts.text:
        return None

    raw_edge_policy = apply_raw_edge_policy(
        raw_text=raw_text,
        result_text=resolved_parts.text,
    )
    if raw_edge_policy.fell_back_to_raw:
        resolved_parts = _with_cleared_mapped_metadata(resolved_parts)

    resolution_method = _resolution_method_for_parts(
        mapped_line_count=resolved_parts.mapped_line_count,
        raw_line_count=resolved_parts.raw_line_count,
        preserved_raw_edges=raw_edge_policy.preserved_raw_edges,
        fell_back_to_raw=raw_edge_policy.fell_back_to_raw,
    )
    text_match_score = round(raw_edge_policy.text_match_score, 4)
    debug_metrics = _build_resolution_debug_metrics(
        resolution_method=resolution_method,
        text_match_score=text_match_score,
        raw_text=raw_text,
        resolved_text=raw_edge_policy.text,
        selected_line_count=len(selected_lines),
        selected_page_indices=tuple(sorted(page_rects)),
        resolved_parts=resolved_parts,
        raw_edge_policy=raw_edge_policy,
    )
    return SelectionResolutionResult(
        text=raw_edge_policy.text,
        raw_pdf_text=raw_text,
        sentence_indices=resolved_parts.sentence_indices,
        source_offsets=resolved_parts.source_offsets,
        matched_page_indices=resolved_parts.matched_page_indices,
        line_regions=resolved_parts.line_regions,
        matched_blocks_by_page=resolved_parts.matched_blocks_by_page,
        text_match_score=text_match_score,
        resolution_method=resolution_method,
        debug_metrics=debug_metrics,
    )


def _resolver_alignment_lines(
    alignment: Mapping[str, Any] | SelectionAlignmentIndex,
    *,
    markdown_text: str | None,
) -> tuple[AlignmentLineReadModel, ...]:
    if isinstance(alignment, SelectionAlignmentIndex):
        return alignment.lines

    return parse_alignment_line_read_models(
        alignment["lines"] if "lines" in alignment else [],
        markdown_text=markdown_text,
        error_cls=SelectionAlignmentInvariantError,
    )


def _select_alignment_lines(
    lines: tuple[AlignmentLineReadModel, ...],
    page_rects: Mapping[int, tuple[_SelectionRect, ...]],
) -> tuple[AlignmentLineReadModel, ...]:
    selected_lines: list[AlignmentLineReadModel] = []
    for line in lines:
        rects = page_rects.get(line.page_index)
        if rects is None:
            continue
        bbox = list(line.bbox_2d)
        for sel_rect in rects:
            rect = sel_rect.as_tuple
            # EmbedPDF selections can clip line ascenders or descenders, so the
            # center-point test is paired with a small overlap threshold.
            if (
                _center_inside_rect(bbox, rect)
                or _line_overlap_ratio(bbox, rect) > _LINE_OVERLAP_THRESHOLD
            ):
                selected_lines.append(line)
                break
    selected_lines.sort(
        key=lambda line: (
            line.page_index,
            line.global_line_index,
        )
    )
    return tuple(selected_lines)


# ---------------------------------------------------------------------------
# Selected-line text assembly
# ---------------------------------------------------------------------------


def _resolve_selection_parts(
    *,
    selected_lines: tuple[AlignmentLineReadModel, ...],
    raw_text: str,
    markdown_text: str | None,
    sentence_spans: Sequence[MarkdownSentenceSpan],
) -> _ResolvedSelectionParts:
    accumulator = _PartsAccumulator(sentence_spans)
    partial_expansion = _partial_line_expansion_candidate(
        selected_lines=selected_lines,
        raw_text=raw_text,
        markdown_text=markdown_text,
    )
    if partial_expansion is not None:
        # A single partial-line raw selection should resolve to its full mapped
        # markdown fragment when the raw text uniquely identifies that fragment.
        line, fragment = partial_expansion
        accumulator.add_line_metadata(line)
        accumulator.mapped_line_count += 1
        accumulator.partial_line_expanded = True
        accumulator.partial_line_expansion_count = 1
        accumulator.text_parts.append(_fragment_text(fragment, markdown_text).strip())
        accumulator.add_fragment_metadata((fragment,))
    else:
        for group in _grouped_selected_lines(selected_lines):
            for line in group:
                accumulator.add_line_metadata(line)

            group_span = _markdown_span_for_group(
                group=group,
                markdown_text=markdown_text,
            )
            if group_span is not None and markdown_text is not None:
                for line in group[: group_span.first_mapped_index]:
                    text = line.text
                    if text.strip():
                        accumulator.raw_line_count += 1
                        accumulator.text_parts.append(text)

                accumulator.mapped_line_count += (
                    group_span.last_mapped_index - group_span.first_mapped_index + 1
                )
                accumulator.text_parts.append(
                    markdown_text[group_span.start : group_span.end].strip()
                )
                accumulator.add_fragment_metadata(group_span.bounded_fragments)

                for line in group[group_span.last_mapped_index + 1 :]:
                    text = line.text
                    if text.strip():
                        accumulator.raw_line_count += 1
                        accumulator.text_parts.append(text)
                continue

            for line in group:
                fragments = _line_fragments(line, markdown_text)

                if fragments:
                    accumulator.mapped_line_count += 1
                    accumulator.text_parts.append(
                        _join_selection_parts(
                            [
                                _fragment_text(fragment, markdown_text)
                                for fragment in fragments
                            ]
                        )
                    )
                    accumulator.add_fragment_metadata(fragments)
                else:
                    text = line.text
                    if text.strip():
                        accumulator.raw_line_count += 1
                        accumulator.text_parts.append(text)

    return accumulator.freeze()


# ---------------------------------------------------------------------------
# Partial-line expansion and bounded line groups
# ---------------------------------------------------------------------------


def _partial_line_expansion_candidate(
    *,
    selected_lines: tuple[AlignmentLineReadModel, ...],
    raw_text: str,
    markdown_text: str | None,
) -> tuple[AlignmentLineReadModel, AlignmentFragmentReadModel] | None:
    if len(selected_lines) != 1:
        return None
    raw_compact = _compact_normalized_text(raw_text)
    if not raw_compact:
        return None

    candidates: list[tuple[AlignmentLineReadModel, AlignmentFragmentReadModel]] = []
    for line in selected_lines:
        line_compact = _compact_normalized_text(line.text)
        if not line_compact or len(raw_compact) >= len(line_compact):
            continue

        matching_fragments = [
            fragment
            for fragment in _line_fragments(line, markdown_text)
            if raw_compact
            in _compact_normalized_text(_fragment_text(fragment, markdown_text))
        ]
        if len(matching_fragments) == 1:
            candidates.append((line, matching_fragments[0]))

    if len(candidates) != 1:
        return None
    return candidates[0]


def _grouped_selected_lines(
    selected_lines: tuple[AlignmentLineReadModel, ...],
) -> tuple[tuple[AlignmentLineReadModel, ...], ...]:
    groups: list[list[AlignmentLineReadModel]] = []
    for line in selected_lines:
        if not groups:
            groups.append([line])
            continue
        previous = groups[-1][-1]
        if (
            line.page_index == previous.page_index
            and line.global_line_index == previous.global_line_index + 1
        ):
            groups[-1].append(line)
        else:
            groups.append([line])
    return tuple(tuple(group) for group in groups)


def _markdown_span_for_group(
    *,
    group: tuple[AlignmentLineReadModel, ...],
    markdown_text: str | None,
) -> _MarkdownSpanForGroup | None:
    if not markdown_text:
        return None

    mapped_line_fragments: list[tuple[int, tuple[AlignmentFragmentReadModel, ...]]] = []
    for line_index, line in enumerate(group):
        fragments = tuple(
            fragment
            for fragment in _line_fragments(line, markdown_text)
            if _fragment_offsets(fragment) is not None
        )
        if fragments:
            mapped_line_fragments.append((line_index, fragments))

    if len(mapped_line_fragments) < 2:
        return None

    first_mapped_index = mapped_line_fragments[0][0]
    last_mapped_index = mapped_line_fragments[-1][0]
    bounded_fragments = tuple(
        fragment
        for line_index, fragments in mapped_line_fragments
        if first_mapped_index <= line_index <= last_mapped_index
        for fragment in fragments
    )
    offsets = [
        offset
        for fragment in bounded_fragments
        if (offset := _fragment_offsets(fragment))
    ]
    if not offsets or len(offsets) != len(bounded_fragments):
        return None

    start = min(offset[0] for offset in offsets)
    end = max(offset[1] for offset in offsets)
    if start < 0 or start >= end or end > len(markdown_text):
        return None

    fragment_chars = sum(offset[1] - offset[0] for offset in offsets)
    bounded_raw_chars = len(
        " ".join(
            line.text.strip()
            for line in group[first_mapped_index : last_mapped_index + 1]
            if line.text.strip()
        )
    )
    max_reasonable_span = max(1000, max(fragment_chars, bounded_raw_chars) * 4)
    if end - start > max_reasonable_span:
        return None

    return _MarkdownSpanForGroup(
        start=start,
        end=end,
        first_mapped_index=first_mapped_index,
        last_mapped_index=last_mapped_index,
        bounded_fragments=bounded_fragments,
    )


def _line_fragments(
    line: AlignmentLineReadModel,
    markdown_text: str | None,
) -> tuple[AlignmentFragmentReadModel, ...]:
    fragments = [
        fragment
        for fragment in line.markdown_fragments
        if _fragment_text(fragment, markdown_text).strip()
    ]
    fragments.sort(
        key=lambda fragment: (
            fragment.markdown_start or 0,
            fragment.markdown_end or 0,
        )
    )
    return tuple(fragments)


def _fragment_text(
    fragment: AlignmentFragmentReadModel, markdown_text: str | None
) -> str:
    if isinstance(fragment.text, str) and fragment.text.strip():
        return fragment.text
    offsets = _fragment_offsets(fragment)
    if offsets is None or markdown_text is None:
        return ""
    start, end = offsets
    if start < 0 or end > len(markdown_text):
        return ""
    return markdown_text[start:end]


def _fragment_offsets(fragment: AlignmentFragmentReadModel) -> tuple[int, int] | None:
    if fragment.markdown_start is None or fragment.markdown_end is None:
        return None
    if fragment.markdown_start >= fragment.markdown_end:
        return None
    return fragment.markdown_start, fragment.markdown_end


# ---------------------------------------------------------------------------
# Raw fallback, method classification, and debug metrics
# ---------------------------------------------------------------------------


def _with_cleared_mapped_metadata(
    parts: _ResolvedSelectionParts,
) -> _ResolvedSelectionParts:
    return _ResolvedSelectionParts(
        text=parts.text,
        sentence_indices=(),
        source_offsets=SelectionOffsets(start=None, end=None),
        matched_page_indices=(),
        line_regions=(),
        matched_blocks_by_page=(),
        mapped_line_count=parts.mapped_line_count,
        raw_line_count=parts.raw_line_count,
        partial_line_expanded=parts.partial_line_expanded,
        partial_line_expansion_count=parts.partial_line_expansion_count,
    )


def _resolution_method_for_parts(
    *,
    mapped_line_count: int,
    raw_line_count: int,
    preserved_raw_edges: bool,
    fell_back_to_raw: bool,
) -> BaseSelectionResolutionMethod:
    if mapped_line_count and raw_line_count:
        resolution_method = "alignment_mixed"
    elif mapped_line_count:
        resolution_method = "alignment"
    else:
        resolution_method = "raw_pdf_text"
    if preserved_raw_edges and resolution_method == "alignment":
        resolution_method = "alignment_mixed"
    if fell_back_to_raw:
        resolution_method = "raw_pdf_text"
    return resolution_method


def _build_resolution_debug_metrics(
    *,
    resolution_method: BaseSelectionResolutionMethod,
    text_match_score: float,
    raw_text: str,
    resolved_text: str,
    selected_line_count: int,
    selected_page_indices: tuple[int, ...],
    resolved_parts: _ResolvedSelectionParts,
    raw_edge_policy: RawEdgePolicyResult,
) -> SelectionResolutionDebugMetrics:
    return SelectionResolutionDebugMetrics(
        resolution_method=resolution_method,
        final_resolution_method=resolution_method,
        text_match_score=text_match_score,
        raw_text_length=len(raw_text),
        resolved_text_length=len(resolved_text),
        selected_line_count=selected_line_count,
        mapped_line_count=resolved_parts.mapped_line_count,
        raw_line_count=resolved_parts.raw_line_count,
        selected_page_indices=selected_page_indices,
        preserved_raw_edges=raw_edge_policy.preserved_raw_edges,
        fell_back_to_raw=raw_edge_policy.fell_back_to_raw,
        partial_line_expanded=resolved_parts.partial_line_expanded,
        partial_line_expansion_count=resolved_parts.partial_line_expansion_count,
        has_source_offsets=resolved_parts.source_offsets.has_valid_span,
        statement_expanded=False,
    )


def _sentence_indices_for_span(
    sentence_spans: Sequence[MarkdownSentenceSpan],
    start: int,
    end: int,
) -> list[int]:
    if start >= end:
        return []
    indices: list[int] = []
    for sentence in sentence_spans:
        if sentence.end <= start:
            continue
        if sentence.start >= end:
            break
        indices.append(sentence.sentence_index)
    return indices
