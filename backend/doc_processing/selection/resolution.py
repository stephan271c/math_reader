"""Resolve PDF selection geometry to OCR markdown when alignment allows it.

The resolver treats alignment-backed markdown as the preferred source, raw PDF
line text as an explicit fallback, and statement expansion as later
post-processing outside this module. Partial lines have one recall-first path:
smallest explaining fragment, whole mapped line, then raw selected text. Future
selection experiments belong to the ordered-anchor contextual hybrid in todo 1410.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
from typing import Any, Literal, TypeGuard

from doc_processing.layout.geometry import bbox_overlap_ratio_by_smaller_area
from doc_processing.matching.normalization import RenderedAlignmentTokens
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
_SELECTION_PART_OVERLAP_MIN_TOKENS = 3
PartialLineOutcome = Literal[
    "not_applicable",
    "smallest_mapped_fragment",
    "whole_mapped_line",
    "raw_selected_text",
]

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
TEXT_MATCH_SCORE_SEMANTICS = "legacy_sequence_matcher_ratio_v1_not_used_for_policy"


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
class InpaintingGapEvidence:
    """Primitive gap outcomes; total and rejected counts are exact derivatives."""

    accepted_gap_count: int = 0
    crossing_rejected_gap_count: int = 0
    over_budget_rejected_gap_count: int = 0

    def __post_init__(self) -> None:
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (
                self.accepted_gap_count,
                self.crossing_rejected_gap_count,
                self.over_budget_rejected_gap_count,
            )
        ):
            raise SelectionAlignmentInvariantError(
                "Inpainting gap evidence counts must be non-negative integers."
            )

    @property
    def rejected_gap_count(self) -> int:
        return self.crossing_rejected_gap_count + self.over_budget_rejected_gap_count

    @property
    def gap_count(self) -> int:
        return self.accepted_gap_count + self.rejected_gap_count


@dataclass(frozen=True, slots=True)
class SelectionResolutionDebugMetrics:
    """Canonical resolver evidence projected flat only at the API boundary."""

    resolution_method: SelectionResolutionMethod
    raw_text_length: int
    resolved_text_length: int
    selected_line_count: int
    mapped_line_count: int
    raw_line_count: int
    selected_page_indices: tuple[int, ...]
    partial_line_expanded: bool
    partial_line_expansion_count: int
    has_source_offsets: bool
    raw_edge_policy: RawEdgePolicyResult
    partial_line_outcome: PartialLineOutcome = "not_applicable"
    partial_line_ambiguous: bool = False
    partial_line_genuinely_partial_width: bool = False
    alignment_context_envelope_kinds: tuple[str, ...] = ()
    inpainting: InpaintingGapEvidence = InpaintingGapEvidence()

    @property
    def alignment_context_widened(self) -> bool:
        return any(kind != "core" for kind in self.alignment_context_envelope_kinds)

    @property
    def final_resolution_method(self) -> SelectionResolutionMethod:
        """Compatibility projection before application-layer expansion."""
        return self.resolution_method

    @property
    def statement_expanded(self) -> bool:
        """Statement expansion is an application overlay, absent in the resolver."""
        return False

    @property
    def text_match_score(self) -> float:
        return round(self.raw_edge_policy.text_match_score, 4)

    @property
    def text_match_score_semantics(self) -> str:
        return TEXT_MATCH_SCORE_SEMANTICS

    @property
    def preserved_raw_edges(self) -> bool:
        return self.raw_edge_policy.preserved_raw_edges

    @property
    def fell_back_to_raw(self) -> bool:
        return self.raw_edge_policy.fell_back_to_raw

    @property
    def raw_coverage(self) -> float:
        return round(self.raw_edge_policy.evidence.raw_coverage, 4)

    @property
    def candidate_excess_token_count(self) -> int:
        return self.raw_edge_policy.evidence.candidate_excess_token_count

    @property
    def candidate_excess_ratio(self) -> float:
        return round(self.raw_edge_policy.evidence.candidate_excess_ratio, 4)

    @property
    def candidate_extra_token_budget(self) -> int:
        return self.raw_edge_policy.evidence.candidate_extra_token_budget

    @property
    def unmatched_raw_only_at_edges(self) -> bool:
        return self.raw_edge_policy.evidence.unmatched_raw_only_at_edges

    @property
    def raw_edge_outcome_reason(self) -> str:
        return self.raw_edge_policy.outcome_reason

    @property
    def ordered_correspondence_count(self) -> int:
        return self.raw_edge_policy.evidence.correspondence_count

    @property
    def raw_edge_policy_id(self) -> str:
        return self.raw_edge_policy.evidence.policy_id

    @property
    def normalization_profile_id(self) -> str:
        return self.raw_edge_policy.evidence.normalization_profile_id

    @property
    def inpainting_gap_count(self) -> int:
        return self.inpainting.gap_count

    @property
    def inpainting_accepted_gap_count(self) -> int:
        return self.inpainting.accepted_gap_count

    @property
    def inpainting_rejected_gap_count(self) -> int:
        return self.inpainting.rejected_gap_count

    @property
    def inpainting_crossing_gap_count(self) -> int:
        return self.inpainting.crossing_rejected_gap_count

    @property
    def inpainting_over_budget_gap_count(self) -> int:
        return self.inpainting.over_budget_rejected_gap_count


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
    resolution_method: SelectionResolutionMethod
    debug_metrics: SelectionResolutionDebugMetrics

    @property
    def text_match_score(self) -> float:
        """Legacy public score; directional policy never consumes this value."""
        return self.debug_metrics.text_match_score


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
class _OwnedRectangleLines:
    page_index: int
    original_rect_index: int
    canonical_rect_order: int
    lines: tuple[AlignmentLineReadModel, ...]


@dataclass(frozen=True, slots=True)
class _SelectionGeometryResult:
    selected_lines: tuple[AlignmentLineReadModel, ...]
    rectangle_groups: tuple[_OwnedRectangleLines, ...]
    selected_page_indices: tuple[int, ...]

    def with_selected_lines(
        self,
        selected_lines: tuple[AlignmentLineReadModel, ...],
    ) -> _SelectionGeometryResult:
        replacements = {
            (line.page_index, line.global_line_index): line for line in selected_lines
        }
        expected_identities = {
            (line.page_index, line.global_line_index) for line in self.selected_lines
        }
        if replacements.keys() != expected_identities:
            raise SelectionAlignmentInvariantError(
                "Selection geometry line replacement changed line identities"
            )
        return _SelectionGeometryResult(
            selected_lines=selected_lines,
            rectangle_groups=tuple(
                replace(
                    group,
                    lines=tuple(
                        replacements[(line.page_index, line.global_line_index)]
                        for line in group.lines
                    ),
                )
                for group in self.rectangle_groups
            ),
            selected_page_indices=self.selected_page_indices,
        )


@dataclass(frozen=True, slots=True)
class _MappedLineSpan:
    line_index: int
    start: int
    end: int
    occurrence_start: int
    occurrence_end: int
    fragments: tuple[AlignmentFragmentReadModel, ...]


@dataclass(frozen=True, slots=True)
class _PartialLineDecision:
    outcome: PartialLineOutcome
    line: AlignmentLineReadModel | None = None
    fragment: AlignmentFragmentReadModel | None = None
    ambiguous: bool = False
    genuinely_partial_width: bool = False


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
    partial_line_outcome: PartialLineOutcome
    partial_line_ambiguous: bool
    partial_line_genuinely_partial_width: bool
    alignment_context_envelope_kinds: tuple[str, ...]
    markdown_inpainting_applied: bool
    inpainting_accepted_gap_count: int
    inpainting_crossing_gap_count: int
    inpainting_over_budget_gap_count: int


@dataclass(frozen=True, slots=True)
class _SelectionTextPart:
    text: str
    left_context_token_count: int
    right_context_token_count: int


class _PartsAccumulator:
    def __init__(self, sentence_spans: Sequence[MarkdownSentenceSpan]) -> None:
        self.text_parts: list[_SelectionTextPart] = []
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
        self.partial_line_outcome: PartialLineOutcome = "not_applicable"
        self.partial_line_ambiguous = False
        self.partial_line_genuinely_partial_width = False
        self.alignment_context_envelope_kinds: list[str] = []
        self.markdown_inpainting_applied = False
        self.inpainting_accepted_gap_count = 0
        self.inpainting_crossing_gap_count = 0
        self.inpainting_over_budget_gap_count = 0
        self.sentence_spans = sentence_spans
        self.mapped_rectangle_count = 0
        self._current_rectangle_has_mapping = False

    def begin_rectangle(self) -> None:
        self._current_rectangle_has_mapping = False

    def add_text_part(
        self,
        text: str,
        *,
        left_context_token_count: int = 0,
        right_context_token_count: int = 0,
    ) -> None:
        if text.strip():
            self.text_parts.append(
                _SelectionTextPart(
                    text=text,
                    left_context_token_count=left_context_token_count,
                    right_context_token_count=right_context_token_count,
                )
            )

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
        if fragments and not self._current_rectangle_has_mapping:
            self._current_rectangle_has_mapping = True
            self.mapped_rectangle_count += 1
        for fragment in fragments:
            if (
                fragment.envelope_kind is not None
                and fragment.envelope_kind not in self.alignment_context_envelope_kinds
            ):
                self.alignment_context_envelope_kinds.append(fragment.envelope_kind)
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

    def add_markdown_hull_metadata(self, start: int, end: int) -> None:
        self.source_starts.append(start)
        self.source_ends.append(end)
        if self.sentence_spans:
            self._add_sentence_indices(
                _sentence_indices_for_span(self.sentence_spans, start, end)
            )

    def _add_sentence_indices(self, sentence_ids: tuple[int, ...] | list[int]) -> None:
        for sentence_id in sentence_ids:
            if sentence_id not in self.sentence_seen:
                self.sentence_seen.add(sentence_id)
                self.sentence_indices.append(sentence_id)

    def freeze(self) -> _ResolvedSelectionParts:
        # The compatibility API exposes one contiguous source span. Multiple
        # independently selected rectangles may map to disjoint Markdown, so
        # publishing their outer hull would falsely claim unselected content.
        # Keep each rectangle's sentence and line provenance, but leave the
        # single-span field empty.
        source_offsets = (
            SelectionOffsets(start=None, end=None)
            if self.mapped_rectangle_count > 1
            or self.inpainting_crossing_gap_count
            or self.inpainting_over_budget_gap_count
            else SelectionOffsets(
                start=min(self.source_starts, default=None),
                end=max(self.source_ends, default=None),
            )
        )
        matched_blocks = tuple(
            MatchedBlocksByPage(
                page_index=page_index,
                block_indices=tuple(sorted(blocks)),
            )
            for page_index, blocks in sorted(self.blocks_by_page.items())
        )
        return _ResolvedSelectionParts(
            text=_join_deduplicated_selection_parts(self.text_parts),
            sentence_indices=tuple(self.sentence_indices),
            source_offsets=source_offsets,
            matched_page_indices=tuple(sorted(self.page_indices)),
            line_regions=tuple(self.line_regions),
            matched_blocks_by_page=matched_blocks,
            mapped_line_count=self.mapped_line_count,
            raw_line_count=self.raw_line_count,
            partial_line_expanded=self.partial_line_expanded,
            partial_line_expansion_count=self.partial_line_expansion_count,
            partial_line_outcome=self.partial_line_outcome,
            partial_line_ambiguous=self.partial_line_ambiguous,
            partial_line_genuinely_partial_width=(
                self.partial_line_genuinely_partial_width
            ),
            alignment_context_envelope_kinds=tuple(
                self.alignment_context_envelope_kinds
            ),
            markdown_inpainting_applied=self.markdown_inpainting_applied,
            inpainting_accepted_gap_count=self.inpainting_accepted_gap_count,
            inpainting_crossing_gap_count=self.inpainting_crossing_gap_count,
            inpainting_over_budget_gap_count=self.inpainting_over_budget_gap_count,
        )


def _join_selection_parts(parts: list[str]) -> str:
    return " ".join(part.strip() for part in parts if part.strip())


def _join_deduplicated_selection_parts(parts: list[_SelectionTextPart]) -> str:
    assembled = ""
    previous_right_context_token_count = 0
    for part in parts:
        current = part.text.strip()
        overlap_token_budget = max(
            previous_right_context_token_count,
            part.left_context_token_count,
        )
        if assembled and overlap_token_budget:
            current = _trim_repeated_part_prefix(
                assembled,
                current,
                maximum_overlap_tokens=overlap_token_budget,
            )
        if not current:
            previous_right_context_token_count = max(
                previous_right_context_token_count,
                part.right_context_token_count,
            )
            continue
        assembled = _join_selection_parts([assembled, current])
        previous_right_context_token_count = part.right_context_token_count
    return assembled


def _trim_repeated_part_prefix(
    left: str,
    right: str,
    *,
    maximum_overlap_tokens: int,
) -> str:
    left_tokens = RenderedAlignmentTokens.from_text(left).tokens
    right_tokens = RenderedAlignmentTokens.from_text(right).tokens
    maximum = min(len(left_tokens), len(right_tokens), maximum_overlap_tokens)
    for count in range(maximum, _SELECTION_PART_OVERLAP_MIN_TOKENS - 1, -1):
        if tuple(item.value for item in left_tokens[-count:]) != tuple(
            item.value for item in right_tokens[:count]
        ):
            continue
        if count == len(right_tokens):
            return ""
        return right[right_tokens[count].raw_start :].lstrip()
    return right


def _compact_normalized_text(value: str) -> str:
    return "".join(RenderedAlignmentTokens.from_text(value).values)


# ---------------------------------------------------------------------------
# Selection geometry and alignment-shard parsing
# ---------------------------------------------------------------------------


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
    return bbox_overlap_ratio_by_smaller_area(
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
    selection_geometry = _select_alignment_geometry(lines, page_rects)
    selected_lines = selection_geometry.selected_lines
    if not selected_lines:
        return None

    resolved_parts = _resolve_selection_parts(
        selection_geometry=selection_geometry,
        raw_text=raw_text,
        markdown_text=markdown_text,
        sentence_spans=resolved_sentence_spans,
        page_rects=page_rects,
    )
    if not resolved_parts.text:
        return None

    raw_edge_policy = apply_raw_edge_policy(
        raw_text=raw_text,
        result_text=resolved_parts.text,
        preserve_inpainted_markdown=resolved_parts.markdown_inpainting_applied,
    )
    if raw_edge_policy.fell_back_to_raw and markdown_text is not None:
        core_lines = _context_core_retry_lines(
            selected_lines,
            markdown_text=markdown_text,
        )
        if core_lines is not None:
            core_parts = _resolve_selection_parts(
                selection_geometry=selection_geometry.with_selected_lines(core_lines),
                raw_text=raw_text,
                markdown_text=markdown_text,
                sentence_spans=resolved_sentence_spans,
                page_rects=page_rects,
            )
            core_raw_edge_policy = apply_raw_edge_policy(
                raw_text=raw_text,
                result_text=core_parts.text,
                preserve_inpainted_markdown=(core_parts.markdown_inpainting_applied),
            )
            if not core_raw_edge_policy.fell_back_to_raw:
                resolved_parts = core_parts
                raw_edge_policy = core_raw_edge_policy
    if raw_edge_policy.fell_back_to_raw:
        resolved_parts = _with_cleared_mapped_metadata(resolved_parts)

    resolution_method = _resolution_method_for_parts(
        mapped_line_count=resolved_parts.mapped_line_count,
        raw_line_count=resolved_parts.raw_line_count,
        preserved_raw_edges=raw_edge_policy.preserved_raw_edges,
        fell_back_to_raw=raw_edge_policy.fell_back_to_raw,
    )
    debug_metrics = _build_resolution_debug_metrics(
        resolution_method=resolution_method,
        raw_text=raw_text,
        resolved_text=raw_edge_policy.text,
        selected_line_count=len(selected_lines),
        selected_page_indices=selection_geometry.selected_page_indices,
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


def _select_alignment_geometry(
    lines: tuple[AlignmentLineReadModel, ...],
    page_rects: Mapping[int, tuple[_SelectionRect, ...]],
) -> _SelectionGeometryResult:
    ordered_rects_by_page = {
        page_index: tuple(
            sorted(
                enumerate(rects),
                key=lambda item: (
                    item[1].y0,
                    item[1].x0,
                    item[1].y1,
                    item[1].x1,
                    item[0],
                ),
            )
        )
        for page_index, rects in page_rects.items()
    }
    selected_lines: list[AlignmentLineReadModel] = []
    lines_by_owner: dict[tuple[int, int], list[AlignmentLineReadModel]] = {}
    for line in lines:
        rects = ordered_rects_by_page.get(line.page_index)
        if rects is None:
            continue
        bbox = list(line.bbox_2d)
        for canonical_order, (original_rect_index, sel_rect) in enumerate(rects):
            rect = sel_rect.as_tuple
            # EmbedPDF selections can clip line ascenders or descenders, so the
            # center-point test is paired with a small overlap threshold.
            if (
                _center_inside_rect(bbox, rect)
                or _line_overlap_ratio(bbox, rect) > _LINE_OVERLAP_THRESHOLD
            ):
                selected_lines.append(line)
                lines_by_owner.setdefault(
                    (line.page_index, original_rect_index), []
                ).append(line)
                break
    selected_lines.sort(
        key=lambda line: (
            line.page_index,
            line.global_line_index,
        )
    )
    rectangle_groups = [
        _OwnedRectangleLines(
            page_index=page_index,
            original_rect_index=original_rect_index,
            canonical_rect_order=canonical_order,
            lines=tuple(
                sorted(
                    lines_by_owner[(page_index, original_rect_index)],
                    key=lambda line: (line.page_index, line.global_line_index),
                )
            ),
        )
        for page_index, ordered_rects in sorted(ordered_rects_by_page.items())
        for canonical_order, (original_rect_index, _rect) in enumerate(ordered_rects)
        if (page_index, original_rect_index) in lines_by_owner
    ]
    rectangle_groups.sort(
        key=lambda group: (
            group.lines[0].page_index,
            group.lines[0].global_line_index,
        )
    )
    return _SelectionGeometryResult(
        selected_lines=tuple(selected_lines),
        rectangle_groups=tuple(rectangle_groups),
        selected_page_indices=tuple(sorted(page_rects)),
    )


def _context_core_retry_lines(
    selected_lines: tuple[AlignmentLineReadModel, ...],
    *,
    markdown_text: str,
) -> tuple[AlignmentLineReadModel, ...] | None:
    """Project rejected context envelopes back to their mapped cores."""
    changed = False
    output: list[AlignmentLineReadModel] = []
    for line in selected_lines:
        fragments: list[AlignmentFragmentReadModel] = []
        for fragment in line.markdown_fragments:
            core_start = fragment.core_markdown_start
            core_end = fragment.core_markdown_end
            retryable = (
                core_start is not None
                and core_end is not None
                and fragment.markdown_start is not None
                and fragment.markdown_end is not None
                and (core_start, core_end)
                != (fragment.markdown_start, fragment.markdown_end)
            )
            if not retryable:
                fragments.append(fragment)
                continue
            changed = True
            fragments.append(
                replace(
                    fragment,
                    text=markdown_text[core_start:core_end],
                    markdown_start=core_start,
                    markdown_end=core_end,
                    envelope_kind="core",
                )
            )
        output.append(replace(line, markdown_fragments=tuple(fragments)))
    return tuple(output) if changed else None


# ---------------------------------------------------------------------------
# Selected-line text assembly
# ---------------------------------------------------------------------------


def _resolve_selection_parts(
    *,
    selection_geometry: _SelectionGeometryResult,
    raw_text: str,
    markdown_text: str | None,
    sentence_spans: Sequence[MarkdownSentenceSpan],
    page_rects: Mapping[int, tuple[_SelectionRect, ...]],
) -> _ResolvedSelectionParts:
    selected_lines = selection_geometry.selected_lines
    accumulator = _PartsAccumulator(sentence_spans)
    partial_decision = _partial_line_decision(
        selected_lines=selected_lines,
        raw_text=raw_text,
        markdown_text=markdown_text,
        page_rects=page_rects,
    )
    accumulator.partial_line_outcome = partial_decision.outcome
    accumulator.partial_line_ambiguous = partial_decision.ambiguous
    accumulator.partial_line_genuinely_partial_width = (
        partial_decision.genuinely_partial_width
    )
    if (
        partial_decision.outcome == "smallest_mapped_fragment"
        and partial_decision.line is not None
        and partial_decision.fragment is not None
    ):
        accumulator.begin_rectangle()
        line = partial_decision.line
        fragment = partial_decision.fragment
        accumulator.add_line_metadata(line)
        accumulator.mapped_line_count += 1
        accumulator.partial_line_expanded = True
        accumulator.partial_line_expansion_count = 1
        accumulator.add_text_part(
            _fragment_text(fragment, markdown_text).strip(),
            left_context_token_count=_fragment_left_context_token_count(
                fragment,
                markdown_text,
            ),
            right_context_token_count=_fragment_right_context_token_count(
                fragment,
                markdown_text,
            ),
        )
        accumulator.add_fragment_metadata((fragment,))
    elif (
        partial_decision.outcome == "raw_selected_text"
        and partial_decision.line is not None
    ):
        accumulator.begin_rectangle()
        accumulator.add_line_metadata(partial_decision.line)
        accumulator.raw_line_count += 1
        accumulator.add_text_part(raw_text)
    else:
        for owned_group in selection_geometry.rectangle_groups:
            group = owned_group.lines
            accumulator.begin_rectangle()
            for line in group:
                accumulator.add_line_metadata(line)
            _append_group_parts(
                accumulator=accumulator,
                group=group,
                markdown_text=markdown_text,
            )

    return accumulator.freeze()


# ---------------------------------------------------------------------------
# Partial-line expansion and bounded line groups
# ---------------------------------------------------------------------------


def _partial_line_decision(
    *,
    selected_lines: tuple[AlignmentLineReadModel, ...],
    raw_text: str,
    markdown_text: str | None,
    page_rects: Mapping[int, tuple[_SelectionRect, ...]],
) -> _PartialLineDecision:
    current = _current_partial_line_decision(
        selected_lines=selected_lines,
        raw_text=raw_text,
        markdown_text=markdown_text,
    )
    if current.line is None:
        return current
    return replace(
        current,
        genuinely_partial_width=_is_genuinely_partial_width(
            current.line,
            page_rects,
        ),
    )


def _current_partial_line_decision(
    *,
    selected_lines: tuple[AlignmentLineReadModel, ...],
    raw_text: str,
    markdown_text: str | None,
) -> _PartialLineDecision:
    if len(selected_lines) != 1:
        return _PartialLineDecision(outcome="not_applicable")
    line = selected_lines[0]
    raw_compact = _compact_normalized_text(raw_text)
    if not raw_compact:
        return _PartialLineDecision(outcome="raw_selected_text", line=line)
    line_compact = _compact_normalized_text(line.text)
    if not line_compact or len(raw_compact) >= len(line_compact):
        return _PartialLineDecision(outcome="not_applicable")

    fragments = _line_fragments(line, markdown_text)
    if not fragments:
        return _PartialLineDecision(outcome="raw_selected_text", line=line)

    explaining: list[tuple[int, int, AlignmentFragmentReadModel]] = []
    for fragment in fragments:
        compact = _compact_normalized_text(_fragment_text(fragment, markdown_text))
        occurrence_count = compact.count(raw_compact)
        if occurrence_count:
            explaining.append((len(compact), occurrence_count, fragment))
    if not explaining:
        return _PartialLineDecision(outcome="whole_mapped_line", line=line)

    explaining.sort(
        key=lambda item: (
            item[0],
            _fragment_offsets(item[2]) or (0, 0),
        )
    )
    smallest_length = explaining[0][0]
    smallest = [item for item in explaining if item[0] == smallest_length]
    ambiguous = len(smallest) != 1 or smallest[0][1] != 1
    if ambiguous:
        return _PartialLineDecision(
            outcome="whole_mapped_line",
            line=line,
            ambiguous=True,
        )
    return _PartialLineDecision(
        outcome="smallest_mapped_fragment",
        line=line,
        fragment=smallest[0][2],
    )


def _is_genuinely_partial_width(
    line: AlignmentLineReadModel,
    page_rects: Mapping[int, tuple[_SelectionRect, ...]],
) -> bool:
    line_x0, line_y0, line_x1, line_y1 = line.bbox_2d
    relevant_rects = [
        rect
        for rect in page_rects.get(line.page_index, ())
        if rect.y0 < line_y1 and rect.y1 > line_y0
    ]
    if not relevant_rects:
        return False
    selected_x0 = min(rect.x0 for rect in relevant_rects)
    selected_x1 = max(rect.x1 for rect in relevant_rects)
    epsilon = max(1e-6, (line_x1 - line_x0) * 1e-6)
    return selected_x0 > line_x0 + epsilon or selected_x1 < line_x1 - epsilon


def _append_group_parts(
    *,
    accumulator: _PartsAccumulator,
    group: tuple[AlignmentLineReadModel, ...],
    markdown_text: str | None,
) -> None:
    mapped_spans = _mapped_line_spans(group=group, markdown_text=markdown_text)
    if markdown_text is None or len(mapped_spans) < 2:
        _append_individual_lines(
            accumulator=accumulator,
            lines=group,
            markdown_text=markdown_text,
        )
        return

    first = mapped_spans[0]
    last = mapped_spans[-1]
    crossing_gap_count = _mapped_span_crossing_gap_count(mapped_spans)
    if crossing_gap_count:
        # A rectangle is one contiguous selection. If its anchors genuinely
        # reverse document order, resolve the rectangle atomically from raw
        # text instead of publishing Markdown + raw + Markdown.
        accumulator.inpainting_crossing_gap_count += crossing_gap_count
        _append_raw_lines(accumulator=accumulator, lines=group)
        return
    _append_individual_lines(
        accumulator=accumulator,
        lines=group[: first.line_index],
        markdown_text=markdown_text,
    )
    _append_mapped_hull(
        accumulator=accumulator,
        spans=mapped_spans,
        markdown_text=markdown_text,
    )
    _append_individual_lines(
        accumulator=accumulator,
        lines=group[last.line_index + 1 :],
        markdown_text=markdown_text,
    )


def _mapped_line_spans(
    *,
    group: tuple[AlignmentLineReadModel, ...],
    markdown_text: str | None,
) -> tuple[_MappedLineSpan, ...]:
    if markdown_text is None:
        return ()
    output: list[_MappedLineSpan] = []
    for line_index, line in enumerate(group):
        fragments = tuple(
            fragment
            for fragment in _line_fragments(line, markdown_text)
            if _fragment_offsets(fragment) is not None
        )
        offsets = tuple(
            offset
            for fragment in fragments
            if (offset := _fragment_offsets(fragment)) is not None
        )
        if not offsets:
            continue
        occurrence_offset_items: list[tuple[int, int]] = []
        for fragment in fragments:
            occurrence_offset = _fragment_occurrence_offsets(fragment)
            if occurrence_offset is not None:
                occurrence_offset_items.append(occurrence_offset)
        occurrence_offsets = tuple(occurrence_offset_items)
        if not occurrence_offsets:
            continue
        start = min(offset[0] for offset in offsets)
        end = max(offset[1] for offset in offsets)
        if start < 0 or start >= end or end > len(markdown_text):
            continue
        output.append(
            _MappedLineSpan(
                line_index=line_index,
                start=start,
                end=end,
                occurrence_start=min(offset[0] for offset in occurrence_offsets),
                occurrence_end=max(offset[1] for offset in occurrence_offsets),
                fragments=fragments,
            )
        )
    return tuple(output)


def _mapped_span_crossing_gap_count(spans: tuple[_MappedLineSpan, ...]) -> int:
    component_start = spans[0].occurrence_start
    component_end = spans[0].occurrence_end
    crossing_gap_count = 0
    for current in spans[1:]:
        # Nested and overlapping evidence describes one Markdown component,
        # regardless of which line contributed the wider occurrence. A later
        # disjoint component that sits wholly before the current one is the
        # actual crossing case.
        if current.occurrence_end <= component_start:
            crossing_gap_count += 1
            component_start = current.occurrence_start
            component_end = current.occurrence_end
            continue
        if current.occurrence_start <= component_end:
            component_start = min(component_start, current.occurrence_start)
            component_end = max(component_end, current.occurrence_end)
            continue
        component_start = current.occurrence_start
        component_end = current.occurrence_end
    return crossing_gap_count


def _mapped_span_inpainting_gap_count(spans: tuple[_MappedLineSpan, ...]) -> int:
    component_end = spans[0].occurrence_end
    previous_line_index = spans[0].line_index
    gap_count = 0
    for current in spans[1:]:
        if (
            current.line_index > previous_line_index + 1
            or current.occurrence_start > component_end
        ):
            gap_count += 1
        component_end = max(component_end, current.occurrence_end)
        previous_line_index = current.line_index
    return gap_count


def _append_mapped_hull(
    *,
    accumulator: _PartsAccumulator,
    spans: tuple[_MappedLineSpan, ...],
    markdown_text: str,
) -> None:
    first = spans[0]
    last = spans[-1]
    inpainting_gap_count = _mapped_span_inpainting_gap_count(spans)
    accumulator.markdown_inpainting_applied = (
        accumulator.markdown_inpainting_applied or inpainting_gap_count > 0
    )
    accumulator.inpainting_accepted_gap_count += inpainting_gap_count
    accumulator.mapped_line_count += last.line_index - first.line_index + 1
    fragments = tuple(fragment for item in spans for fragment in item.fragments)
    run_start = min(item.start for item in spans)
    run_end = max(item.end for item in spans)
    left_context_token_count, right_context_token_count = (
        _boundary_context_token_counts(
            fragments,
            start=run_start,
            end=run_end,
            markdown_text=markdown_text,
        )
    )
    accumulator.add_text_part(
        markdown_text[run_start:run_end],
        left_context_token_count=left_context_token_count,
        right_context_token_count=right_context_token_count,
    )
    accumulator.add_markdown_hull_metadata(run_start, run_end)
    accumulator.add_fragment_metadata(fragments)


def _append_individual_lines(
    *,
    accumulator: _PartsAccumulator,
    lines: tuple[AlignmentLineReadModel, ...],
    markdown_text: str | None,
) -> None:
    for line in lines:
        fragments = _line_fragments(line, markdown_text)
        if fragments:
            accumulator.mapped_line_count += 1
            positioned_offsets = [
                (fragment.markdown_start, fragment.markdown_end)
                for fragment in fragments
                if fragment.markdown_start is not None
                and fragment.markdown_end is not None
            ]
            left_context_token_count, right_context_token_count = (
                _boundary_context_token_counts(
                    fragments,
                    start=min(item[0] for item in positioned_offsets),
                    end=max(item[1] for item in positioned_offsets),
                    markdown_text=markdown_text,
                )
                if positioned_offsets
                else (0, 0)
            )
            accumulator.add_text_part(
                _join_selection_parts(
                    [_fragment_text(fragment, markdown_text) for fragment in fragments]
                ),
                left_context_token_count=left_context_token_count,
                right_context_token_count=right_context_token_count,
            )
            accumulator.add_fragment_metadata(fragments)
            continue
        if line.text.strip():
            accumulator.raw_line_count += 1
            accumulator.add_text_part(line.text)


def _append_raw_lines(
    *,
    accumulator: _PartsAccumulator,
    lines: tuple[AlignmentLineReadModel, ...],
) -> None:
    """Append selected PDF line text for one locally rejected mapping region."""

    for line in lines:
        if line.text.strip():
            accumulator.raw_line_count += 1
            accumulator.add_text_part(line.text)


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


def _fragment_occurrence_offsets(
    fragment: AlignmentFragmentReadModel,
) -> tuple[int, int] | None:
    if (
        fragment.core_markdown_start is not None
        and fragment.core_markdown_end is not None
    ):
        return fragment.core_markdown_start, fragment.core_markdown_end
    return _fragment_offsets(fragment)


def _fragment_left_context_token_count(
    fragment: AlignmentFragmentReadModel,
    markdown_text: str | None,
) -> int:
    if (
        markdown_text is None
        or fragment.markdown_start is None
        or fragment.core_markdown_start is None
        or fragment.markdown_start >= fragment.core_markdown_start
    ):
        return 0
    context = markdown_text[fragment.markdown_start : fragment.core_markdown_start]
    return len(RenderedAlignmentTokens.from_text(context).tokens)


def _fragment_right_context_token_count(
    fragment: AlignmentFragmentReadModel,
    markdown_text: str | None,
) -> int:
    if (
        markdown_text is None
        or fragment.markdown_end is None
        or fragment.core_markdown_end is None
        or fragment.core_markdown_end >= fragment.markdown_end
    ):
        return 0
    context = markdown_text[fragment.core_markdown_end : fragment.markdown_end]
    return len(RenderedAlignmentTokens.from_text(context).tokens)


def _boundary_context_token_counts(
    fragments: tuple[AlignmentFragmentReadModel, ...],
    *,
    start: int,
    end: int,
    markdown_text: str | None,
) -> tuple[int, int]:
    return (
        max(
            (
                _fragment_left_context_token_count(fragment, markdown_text)
                for fragment in fragments
                if fragment.markdown_start == start
            ),
            default=0,
        ),
        max(
            (
                _fragment_right_context_token_count(fragment, markdown_text)
                for fragment in fragments
                if fragment.markdown_end == end
            ),
            default=0,
        ),
    )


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
        partial_line_outcome=parts.partial_line_outcome,
        partial_line_ambiguous=parts.partial_line_ambiguous,
        partial_line_genuinely_partial_width=(
            parts.partial_line_genuinely_partial_width
        ),
        alignment_context_envelope_kinds=parts.alignment_context_envelope_kinds,
        markdown_inpainting_applied=parts.markdown_inpainting_applied,
        inpainting_accepted_gap_count=parts.inpainting_accepted_gap_count,
        inpainting_crossing_gap_count=parts.inpainting_crossing_gap_count,
        inpainting_over_budget_gap_count=parts.inpainting_over_budget_gap_count,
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
    raw_text: str,
    resolved_text: str,
    selected_line_count: int,
    selected_page_indices: tuple[int, ...],
    resolved_parts: _ResolvedSelectionParts,
    raw_edge_policy: RawEdgePolicyResult,
) -> SelectionResolutionDebugMetrics:
    return SelectionResolutionDebugMetrics(
        resolution_method=resolution_method,
        raw_text_length=len(raw_text),
        resolved_text_length=len(resolved_text),
        selected_line_count=selected_line_count,
        mapped_line_count=resolved_parts.mapped_line_count,
        raw_line_count=resolved_parts.raw_line_count,
        selected_page_indices=selected_page_indices,
        partial_line_expanded=resolved_parts.partial_line_expanded,
        partial_line_expansion_count=resolved_parts.partial_line_expansion_count,
        has_source_offsets=resolved_parts.source_offsets.has_valid_span,
        raw_edge_policy=raw_edge_policy,
        partial_line_outcome=resolved_parts.partial_line_outcome,
        partial_line_ambiguous=resolved_parts.partial_line_ambiguous,
        partial_line_genuinely_partial_width=(
            resolved_parts.partial_line_genuinely_partial_width
        ),
        alignment_context_envelope_kinds=(
            resolved_parts.alignment_context_envelope_kinds
        ),
        inpainting=InpaintingGapEvidence(
            accepted_gap_count=resolved_parts.inpainting_accepted_gap_count,
            crossing_rejected_gap_count=(resolved_parts.inpainting_crossing_gap_count),
            over_budget_rejected_gap_count=(
                resolved_parts.inpainting_over_budget_gap_count
            ),
        ),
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
