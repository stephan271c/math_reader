"""Post-process resolved selections with statement-index context.

Statement expansion prefers zero-based half-open markdown offsets when the
resolver produced them, then falls back to app line-region overlap. Expansion
requires majority coverage of the combined statement and proof record.
Expansion updates only the response draft; it does not rerun alignment
resolution or mutate persisted statement/index data.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Final, cast
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.selection.response_drafts import ResolvedSelectionDraft
from app.documents.regions import AppLineRegion, normalize_line_regions_for_app
from app.statement_index.schemas import (
    StatementSelectionRecord,
    statement_source_span_offsets,
)
from app.statement_index.queries import StatementIndexQueries
from doc_processing.layout.geometry import bbox_overlap_ratio_by_smaller_area
from doc_processing.markdown.parsing import MarkdownSentenceSpan
from doc_processing.selection.resolution import (
    SelectionOffsets,
    sentence_indices_for_span,
)
from doc_processing.selection.shards import SelectionAlignmentIndex

STATEMENT_EXPANSION_THRESHOLD: Final = 0.5


@dataclass(frozen=True, slots=True)
class StatementPartSpan:
    """Half-open markdown span for a statement or proof part."""

    offsets: SelectionOffsets

    def __post_init__(self) -> None:
        if not isinstance(self.offsets, SelectionOffsets):
            raise DocumentSelectionInvariantError(
                "Statement part span offsets must be SelectionOffsets."
            )
        if not self.offsets.has_valid_span:
            raise DocumentSelectionInvariantError(
                "Statement part span must have a positive markdown offset span."
            )

    @property
    def start(self) -> int:
        return cast(int, self.offsets.start)

    @property
    def end(self) -> int:
        return cast(int, self.offsets.end)

    @property
    def length(self) -> int:
        return self.end - self.start

    def overlap_with(self, selected: SelectionOffsets) -> int:
        if not selected.has_valid_span:
            raise DocumentSelectionInvariantError(
                "Cannot score statement part span against missing selection offsets."
            )
        return _span_overlap(
            self.start,
            self.end,
            cast(int, selected.start),
            cast(int, selected.end),
        )


@dataclass(frozen=True, slots=True)
class StatementSelectionMatch:
    """Scored overlap between a resolved selection and one statement record."""

    statement: StatementSelectionRecord
    coverage: float
    expanded_offsets: SelectionOffsets

    def __post_init__(self) -> None:
        if not math.isfinite(self.coverage) or not 0.0 <= self.coverage <= 1.0:
            raise DocumentSelectionInvariantError(
                "Statement selection match coverage must be between 0.0 and 1.0; "
                f"got {self.coverage!r}."
            )

    @property
    def has_overlap(self) -> bool:
        return self.coverage > 0

    def can_expand(self, threshold: float) -> bool:
        """Apply the production majority-record expansion rule."""

        return self.coverage >= threshold and self.expanded_offsets.has_valid_span


@dataclass(frozen=True, slots=True)
class _StatementExpansionResult:
    """Final compact facts produced by accepted statement expansion matches.

    The current response has one offset interval, so multiple accepted records
    retain the outer hull in document order.
    """

    text: str
    offsets: SelectionOffsets
    sentence_indices: list[int]
    line_regions: list[AppLineRegion]

    @classmethod
    def from_matches(
        cls,
        *,
        markdown_text: str,
        sentence_spans: Sequence[MarkdownSentenceSpan],
        accepted_matches: list[StatementSelectionMatch],
    ) -> _StatementExpansionResult:
        """Collapse accepted statement matches into one expanded response span."""
        if any(not item.has_overlap for item in accepted_matches):
            raise DocumentSelectionInvariantError(
                "Statement expansion candidates must intersect the original selection."
            )
        accepted_matches = sorted(
            accepted_matches,
            key=lambda item: (
                item.expanded_offsets.start
                if item.expanded_offsets.start is not None
                else math.inf,
                item.statement.statement_index,
            ),
        )
        ranges: list[tuple[int, int]] = []
        invalid_indices: list[int] = []
        for item in accepted_matches:
            if not item.expanded_offsets.has_valid_span:
                invalid_indices.append(item.statement.statement_index)
                continue
            ranges.append(
                (
                    cast(int, item.expanded_offsets.start),
                    cast(int, item.expanded_offsets.end),
                )
            )

        if invalid_indices:
            raise DocumentSelectionInvariantError(
                "Statement expansion received accepted statements without valid "
                f"expanded offsets: {invalid_indices}."
            )
        if not ranges:
            raise DocumentSelectionInvariantError(
                "Statement expansion received accepted statements without valid "
                "expanded offsets."
            )

        expand_start = min(start for start, _end in ranges)
        expand_end = max(end for _start, end in ranges)
        offsets = SelectionOffsets(start=expand_start, end=expand_end)
        return cls(
            text=markdown_text[expand_start:expand_end].strip(),
            offsets=offsets,
            sentence_indices=sentence_indices_for_span(
                sentence_spans,
                expand_start,
                expand_end,
            ),
            line_regions=[],
        )


async def expand_selection_to_statements(
    *,
    document_id: UUID,
    markdown_text: str,
    sentence_spans: Sequence[MarkdownSentenceSpan],
    selection: ResolvedSelectionDraft,
    session: AsyncSession,
    alignment_index: SelectionAlignmentIndex,
) -> ResolvedSelectionDraft:
    """Expand final selection facts when statement coverage is high."""
    start = selection.source_offsets.start
    end = selection.source_offsets.end

    if isinstance(start, int) and isinstance(end, int) and start < end:
        # Offset scoring is the precise path: offsets are zero-based, half-open
        # markdown spans carried forward from alignment resolution.
        queries = StatementIndexQueries(session)
        candidates = await queries.find_selection_candidates(
            document_id=document_id,
            spans=[(start, end)],
        )
        scored = [
            _score_statement_by_offsets(statement, start=start, end=end)
            for statement in candidates
        ]
    else:
        # Disjoint rectangles and raw edges intentionally lack one source span.
        # Reverse the existing line-overlap policy onto current page mappings
        # first, including inferred geometry, then query their disjoint spans.
        line_regions = selection.line_regions
        if not line_regions:
            return selection
        queries = StatementIndexQueries(session)
        selection_regions = _SelectionRegionLookup(line_regions)
        candidate_spans = _candidate_spans_for_selection(
            selection_regions, alignment_index=alignment_index
        )
        candidates = await queries.find_selection_candidates(
            document_id=document_id, spans=candidate_spans
        )
        current_regions = _current_statement_line_regions(
            candidates,
            alignment_index=alignment_index,
        )
        scored = [
            _score_statement_by_line_regions(
                statement,
                statement_line_regions=current_regions[statement.statement_index],
                selection_regions=selection_regions,
            )
            for statement in candidates
        ]

    scored = [item for item in scored if item is not None and item.has_overlap]
    if not scored:
        return selection

    accepted_matches = [
        item for item in scored if item.can_expand(STATEMENT_EXPANSION_THRESHOLD)
    ]
    return _apply_statement_expansion(
        selection=selection,
        markdown_text=markdown_text,
        sentence_spans=sentence_spans,
        accepted_matches=accepted_matches,
        alignment_index=alignment_index,
    )


def _apply_statement_expansion(
    *,
    selection: ResolvedSelectionDraft,
    markdown_text: str,
    sentence_spans: Sequence[MarkdownSentenceSpan],
    accepted_matches: list[StatementSelectionMatch],
    alignment_index: SelectionAlignmentIndex,
) -> ResolvedSelectionDraft:
    if not accepted_matches:
        return selection

    expansion = _StatementExpansionResult.from_matches(
        markdown_text=markdown_text,
        sentence_spans=sentence_spans,
        accepted_matches=accepted_matches,
    )
    assert expansion.offsets.start is not None and expansion.offsets.end is not None
    current_line_regions = normalize_line_regions_for_app(
        list(
            alignment_index.line_regions_for_markdown_span(
                expansion.offsets.start,
                expansion.offsets.end,
            )
        ),
        field_name="statement expansion alignment regions",
    )
    return replace(
        selection,
        text=expansion.text,
        source_offsets=expansion.offsets,
        sentence_indices=expansion.sentence_indices,
        line_regions=current_line_regions,
    )


def _span_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def _statement_part_spans(
    statement: StatementSelectionRecord,
) -> list[StatementPartSpan]:
    spans: list[StatementPartSpan] = []
    statement_start, statement_end = statement_source_span_offsets(
        statement.source_span
    )
    statement_span = normalize_statement_part_span(
        statement_index=statement.statement_index,
        part_name="statement",
        start=statement_start,
        end=statement_end,
    )
    if statement_span is not None:
        spans.append(statement_span)
    proof_start, proof_end = statement_source_span_offsets(statement.proof_source_span)
    proof_span = normalize_statement_part_span(
        statement_index=statement.statement_index,
        part_name="proof",
        start=proof_start,
        end=proof_end,
    )
    if proof_span is not None:
        spans.append(proof_span)
    return spans


def normalize_statement_part_span(
    *,
    statement_index: int,
    part_name: str,
    start: object,
    end: object,
) -> StatementPartSpan | None:
    """Validate an optional statement-index markdown span before scoring."""
    if part_name not in ("statement", "proof"):
        raise DocumentSelectionInvariantError(
            "Statement part span part_name must be 'statement' or 'proof'; "
            f"got {part_name!r}."
        )
    if start is None and end is None:
        return None
    field_prefix = f"statement_index={statement_index} {part_name} markdown span"
    if start is None or end is None:
        raise DocumentSelectionInvariantError(
            f"Malformed {field_prefix}: start and end must both be present or absent."
        )
    if isinstance(start, bool) or not isinstance(start, int):
        raise DocumentSelectionInvariantError(
            f"Malformed {field_prefix}: start must be a strict non-negative integer."
        )
    if isinstance(end, bool) or not isinstance(end, int):
        raise DocumentSelectionInvariantError(
            f"Malformed {field_prefix}: end must be a strict non-negative integer."
        )
    if start < 0 or end < 0:
        raise DocumentSelectionInvariantError(
            f"Malformed {field_prefix}: offsets must be non-negative."
        )
    if end <= start:
        raise DocumentSelectionInvariantError(
            f"Malformed {field_prefix}: end must be greater than start."
        )
    return StatementPartSpan(
        offsets=SelectionOffsets(start=start, end=end),
    )


def _expanded_offsets(spans: list[StatementPartSpan]) -> SelectionOffsets:
    if not spans:
        return SelectionOffsets(start=None, end=None)
    return SelectionOffsets(
        start=min(span.start for span in spans),
        end=max(span.end for span in spans),
    )


def _score_statement_by_offsets(
    statement: StatementSelectionRecord,
    *,
    start: int,
    end: int,
) -> StatementSelectionMatch | None:
    """Score statement coverage using statement/proof markdown offset spans."""
    spans = _statement_part_spans(statement)
    if not spans:
        raise DocumentSelectionInvariantError(
            "Statement index overlap candidate has no usable statement/proof "
            f"markdown span for statement_index={statement.statement_index}."
        )
    covered = 0
    selected_offsets = SelectionOffsets(start=start, end=end)
    for span in spans:
        overlap = span.overlap_with(selected_offsets)
        covered += overlap
    total = sum(span.length for span in spans)
    if total <= 0:
        raise DocumentSelectionInvariantError(
            "Statement index overlap candidate has no positive statement/proof "
            f"markdown span length for statement_index={statement.statement_index}."
        )
    record_coverage = covered / total
    return StatementSelectionMatch(
        statement=statement,
        coverage=record_coverage,
        expanded_offsets=_expanded_offsets(spans),
    )


def _score_statement_by_line_regions(
    statement: StatementSelectionRecord,
    *,
    statement_line_regions: list[AppLineRegion],
    selection_regions: _SelectionRegionLookup,
) -> StatementSelectionMatch | None:
    """Score statement coverage by line geometry when source offsets are absent."""
    spans = _statement_part_spans(statement)
    all_regions = statement_line_regions
    if not all_regions:
        return None

    covered = sum(
        1
        for statement_region in all_regions
        if selection_regions.overlaps(statement_region)
    )
    record_coverage = covered / len(all_regions)
    return StatementSelectionMatch(
        statement=statement,
        coverage=record_coverage,
        expanded_offsets=_expanded_offsets(spans),
    )


class _SelectionRegionLookup:
    """Identity matches are constant-time; bbox fallback stays on one page."""

    def __init__(self, regions: Sequence[AppLineRegion]) -> None:
        self.identities = {
            region.identity_key for region in regions if region.identity_key is not None
        }
        self.by_page: dict[int, list[AppLineRegion]] = defaultdict(list)
        self.identityless_by_page: dict[int, list[AppLineRegion]] = defaultdict(list)
        for region in regions:
            self.by_page[region.page_index].append(region)
            if region.identity_key is None:
                self.identityless_by_page[region.page_index].append(region)

    def overlaps(self, region: AppLineRegion) -> bool:
        identity = region.identity_key
        if identity is not None and identity in self.identities:
            return True
        candidates = (
            self.by_page if identity is None else self.identityless_by_page
        ).get(region.page_index, ())
        return any(_line_regions_overlap(selected, region) for selected in candidates)


def _candidate_spans_for_selection(
    selection: _SelectionRegionLookup,
    *,
    alignment_index: SelectionAlignmentIndex,
) -> list[tuple[int, int]]:
    """Superset of every statement with positive existing geometry coverage.

    Every statement region comes from a current mapping overlapping an accepted
    statement/proof span. Testing those same mappings against selected regions
    therefore cannot prune a covered statement, even for unmapped raw lines or
    inferred geometry. Canonical mapping spans can exceed the selected fragment;
    this intentionally admits extra candidates for the final coverage check.
    """
    spans = set()
    for page_index in selection.by_page:
        for mapping in alignment_index.mappings_for_page(page_index):
            line = mapping.line
            region = AppLineRegion(
                page_index=mapping.page_index,
                bbox_2d=mapping.bbox_2d,
                global_line_index=line.global_line_index if line is not None else None,
                block_index=line.block_index if line is not None else None,
                line_index=line.line_index if line is not None else None,
            )
            if selection.overlaps(region):
                spans.add((mapping.markdown_start, mapping.markdown_end))
    # Merge overlapping/adjacent mappings only; never bridge disjoint text.
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _line_regions_overlap(left: AppLineRegion, right: AppLineRegion) -> bool:
    left_key = left.identity_key
    right_key = right.identity_key
    # Stable line identities beat geometry overlap; bbox matching is only a
    # fallback for regions without persisted line identifiers.
    if left_key is not None and right_key is not None:
        return left_key == right_key
    if left.page_index != right.page_index:
        return False
    left_rect = left.bbox_2d
    right_rect = right.bbox_2d
    if left_rect is None or right_rect is None:
        return False
    return bbox_overlap_ratio_by_smaller_area(left_rect, right_rect) > 0.15


def _current_statement_line_regions(
    statements: Sequence[StatementSelectionRecord],
    *,
    alignment_index: SelectionAlignmentIndex,
) -> dict[int, list[AppLineRegion]]:
    """Resolve candidate geometry from Markdown spans, never statement snapshots."""

    output: dict[int, list[AppLineRegion]] = {}
    for statement in statements:
        payloads = []
        for span in _statement_part_spans(statement):
            payloads.extend(
                alignment_index.line_regions_for_markdown_span(span.start, span.end)
            )
        output[statement.statement_index] = normalize_line_regions_for_app(
            list(payloads),
            field_name="statement overlap alignment regions",
        )
    return output
