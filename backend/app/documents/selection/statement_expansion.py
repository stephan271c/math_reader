"""Post-process resolved selections with statement-index context.

Statement expansion prefers zero-based half-open markdown offsets when the
resolver produced them, then falls back to app line-region overlap. Expansion
updates only the response draft; it does not rerun alignment resolution or
mutate persisted statement/index data.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Literal, cast
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.selection.response_drafts import (
    ResolvedSelectionDraft,
    SelectionExpansionDraft,
    SelectionResolvedPage,
    SelectionResolvedRect,
    SelectionStatementDraft,
    statement_expanded_resolution_method,
)
from app.documents.regions import AppLineRegion, bbox_overlap_ratio
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.context import statement_display_name
from app.statement_index.schemas import StatementIndexRecord
from app.statement_index.service import StatementIndexService
from doc_processing.selection.resolution import (
    MatchedBlocksByPage,
    SelectionOffsets,
    SelectionResolutionMethod,
)

_OFFSET_STATEMENT_EXPANSION_THRESHOLD = 0.5
_LINE_REGION_STATEMENT_EXPANSION_THRESHOLD = 0.5
StatementPart = Literal["statement", "proof"]
_STATEMENT_PARTS: tuple[StatementPart, ...] = ("statement", "proof")


@dataclass(frozen=True, slots=True)
class StatementPartSpan:
    """Half-open markdown span for a statement or proof part."""

    part: StatementPart
    offsets: SelectionOffsets

    def __post_init__(self) -> None:
        if self.part not in _STATEMENT_PARTS:
            raise DocumentSelectionInvariantError(
                "Statement part span part must be 'statement' or 'proof'; "
                f"got {self.part!r}."
            )
        if not isinstance(self.offsets, SelectionOffsets):
            raise DocumentSelectionInvariantError(
                "Statement part span offsets must be SelectionOffsets."
            )
        if not self.offsets.has_valid_span:
            raise DocumentSelectionInvariantError(
                f"Statement part span for {self.part!r} must have a positive "
                "markdown offset span."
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

    statement: StatementIndexRecord
    coverage: float
    matched_parts: tuple[StatementPart, ...]
    expanded_offsets: SelectionOffsets

    def __post_init__(self) -> None:
        if not math.isfinite(self.coverage) or not 0.0 <= self.coverage <= 1.0:
            raise DocumentSelectionInvariantError(
                "Statement selection match coverage must be between 0.0 and 1.0; "
                f"got {self.coverage!r}."
            )
        if not isinstance(self.matched_parts, tuple):
            raise DocumentSelectionInvariantError(
                "Statement selection match matched_parts must be an immutable tuple."
            )
        unknown_parts = [
            part for part in self.matched_parts if part not in _STATEMENT_PARTS
        ]
        if unknown_parts:
            raise DocumentSelectionInvariantError(
                "Statement selection match matched_parts must contain only "
                f"'statement' or 'proof'; got {unknown_parts!r}."
            )

    @property
    def has_overlap(self) -> bool:
        return self.coverage > 0

    @property
    def matched_part_names(self) -> list[str]:
        return list(self.matched_parts)

    def can_expand(self, threshold: float) -> bool:
        return self.coverage >= threshold and self.expanded_offsets.has_valid_span


@dataclass(frozen=True, slots=True)
class _StatementExpansionResult:
    """Response-only projection for accepted statement expansion matches."""

    text: str
    offsets: SelectionOffsets
    line_regions: list[AppLineRegion]
    matched_page_indices: list[int]
    matched_blocks_by_page: list[MatchedBlocksByPage]
    resolved_pages: list[SelectionResolvedPage] | None
    expanded_statement_indices: list[int]
    expanded_statement_names: list[str]
    threshold: float
    resolution_method: SelectionResolutionMethod

    @classmethod
    def from_matches(
        cls,
        *,
        result: ResolvedSelectionDraft,
        markdown_text: str,
        expanded: list[StatementSelectionMatch],
        threshold: float,
    ) -> _StatementExpansionResult:
        """Collapse accepted statement matches into one expanded response span."""
        ranges: list[tuple[int, int]] = []
        invalid_indices: list[int] = []
        for item in expanded:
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
        line_regions = _merge_line_regions(item.statement for item in expanded)
        matched_page_indices, matched_blocks_by_page, resolved_pages = (
            _statement_expansion_geometry_projection(line_regions)
        )
        return cls(
            text=markdown_text[expand_start:expand_end].strip(),
            offsets=offsets,
            line_regions=line_regions,
            matched_page_indices=matched_page_indices,
            matched_blocks_by_page=matched_blocks_by_page,
            resolved_pages=resolved_pages,
            expanded_statement_indices=[
                item.statement.statement_index for item in expanded
            ],
            expanded_statement_names=_statement_names(
                item.statement for item in expanded
            ),
            threshold=threshold,
            resolution_method=statement_expanded_resolution_method(
                result.resolution_method
            ),
        )


async def add_statement_context_to_selection(
    *,
    document_id: UUID,
    markdown_text: str,
    result: ResolvedSelectionDraft,
    session: AsyncSession,
) -> ResolvedSelectionDraft:
    """Attach statement context and expand the response when coverage is high."""
    start = result.source_offsets.start
    end = result.source_offsets.end

    if isinstance(start, int) and isinstance(end, int) and start < end:
        # Offset scoring is the precise path: offsets are zero-based, half-open
        # markdown spans carried forward from alignment resolution.
        expansion_threshold = _OFFSET_STATEMENT_EXPANSION_THRESHOLD
        service = StatementIndexService(session)
        candidates = await service.find_overlapping_offsets(
            document_id=document_id,
            start=start,
            end=end,
        )
        scored = [
            _score_statement_by_offsets(statement, start=start, end=end)
            for statement in candidates
        ]
    else:
        # Raw fallback or raw-edge policy can leave no source offsets. In that
        # case, statement context is a geometry overlap over app line regions.
        expansion_threshold = _LINE_REGION_STATEMENT_EXPANSION_THRESHOLD
        line_regions = result.line_regions
        if not line_regions:
            return result.with_updated_debug_metrics()
        service = StatementIndexService(session)
        candidates = await service.list_by_document(document_id=document_id)
        scored = [
            _score_statement_by_line_regions(
                statement,
                selection_line_regions=line_regions,
            )
            for statement in candidates
        ]

    scored = [item for item in scored if item is not None and item.has_overlap]
    if not scored:
        return result.with_updated_debug_metrics()

    catalog = await service.list_catalog_by_document(document_id=document_id)
    statement_names_by_index = {
        statement.statement_index: statement.name
        for statement in catalog
        if statement.name
    }

    expanded = [item for item in scored if item.can_expand(expansion_threshold)]
    result = _apply_statement_expansion(
        result=result,
        markdown_text=markdown_text,
        expanded=expanded,
        threshold=expansion_threshold,
    )

    return replace(
        result,
        statements=[
            SelectionStatementDraft.from_statement(
                item.statement,
                name=statement_display_name(item.statement),
                reference_names=_relationship_names(
                    list(item.statement.references),
                    statement_names_by_index=statement_names_by_index,
                    source_statement=item.statement,
                    field_name="references",
                ),
                used_by_names=_relationship_names(
                    list(item.statement.used_by),
                    statement_names_by_index=statement_names_by_index,
                    source_statement=item.statement,
                    field_name="used_by",
                ),
                matched_parts=item.matched_part_names,
                coverage=item.coverage,
            )
            for item in scored
        ],
    ).with_updated_debug_metrics()


def _apply_statement_expansion(
    *,
    result: ResolvedSelectionDraft,
    markdown_text: str,
    expanded: list[StatementSelectionMatch],
    threshold: float,
) -> ResolvedSelectionDraft:
    if not expanded:
        return result

    expansion = _StatementExpansionResult.from_matches(
        result=result,
        markdown_text=markdown_text,
        expanded=expanded,
        threshold=threshold,
    )
    return _apply_statement_expansion_result(result=result, expansion=expansion)


def _apply_statement_expansion_result(
    *,
    result: ResolvedSelectionDraft,
    expansion: _StatementExpansionResult,
) -> ResolvedSelectionDraft:
    debug_metrics = (
        result.debug_metrics.with_selection_state(
            text=expansion.text,
            offsets=expansion.offsets,
            final_resolution_method=expansion.resolution_method,
            statement_expanded=True,
            expanded_statement_indices=expansion.expanded_statement_indices,
        )
        if result.debug_metrics
        else None
    )

    # Statement expansion rewrites response text and geometry to the accepted
    # statement span while preserving the original offsets in expansion metadata.
    return replace(
        result,
        text=expansion.text,
        source_offsets=expansion.offsets,
        line_regions=expansion.line_regions,
        matched_page_indices=expansion.matched_page_indices,
        matched_blocks_by_page=expansion.matched_blocks_by_page,
        resolved_pages=expansion.resolved_pages,
        selection_expansion=SelectionExpansionDraft(
            original_offsets=result.source_offsets,
            expanded_offsets=expansion.offsets,
            threshold=expansion.threshold,
            expanded_statement_indices=expansion.expanded_statement_indices,
            expanded_statement_names=expansion.expanded_statement_names,
        ),
        resolution_method=expansion.resolution_method,
        debug_metrics=debug_metrics,
    )


def _statement_names(statements: Iterable[StatementIndexRecord]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for statement in statements:
        name = statement_display_name(statement)
        if not name or name in seen:
            continue
        seen.add(name)
        output.append(name)
    return output


def _relationship_names(
    pointers: list[int],
    *,
    statement_names_by_index: dict[int, str],
    source_statement: StatementIndexRecord,
    field_name: str,
) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for pointer in pointers:
        name = statement_names_by_index.get(pointer)
        if not name:
            raise StatementIndexContractError(
                "Statement relationship pointer does not resolve for "
                f"document_id={source_statement.document_id!s}, "
                f"statement_index={source_statement.statement_index}, "
                f"field={field_name}, target_statement_index={pointer}."
            )
        if name in seen:
            continue
        seen.add(name)
        output.append(name)
    return output


def _span_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def _statement_part_spans(
    statement: StatementIndexRecord,
) -> list[StatementPartSpan]:
    spans: list[StatementPartSpan] = []
    statement_span = normalize_statement_part_span(
        statement_index=statement.statement_index,
        part_name="statement",
        start=statement.markdown_start_offset,
        end=statement.markdown_end_offset,
    )
    if statement_span is not None:
        spans.append(statement_span)
    proof_span = normalize_statement_part_span(
        statement_index=statement.statement_index,
        part_name="proof",
        start=statement.proof_markdown_start_offset,
        end=statement.proof_markdown_end_offset,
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
    part = _statement_part(part_name)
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
        part=part,
        offsets=SelectionOffsets(start=start, end=end),
    )


def _statement_part(part_name: str) -> StatementPart:
    if part_name not in _STATEMENT_PARTS:
        raise DocumentSelectionInvariantError(
            "Statement part span part_name must be 'statement' or 'proof'; "
            f"got {part_name!r}."
        )
    return cast(StatementPart, part_name)


def _expanded_offsets(spans: list[StatementPartSpan]) -> SelectionOffsets:
    if not spans:
        return SelectionOffsets(start=None, end=None)
    return SelectionOffsets(
        start=min(span.start for span in spans),
        end=max(span.end for span in spans),
    )


def _score_statement_by_offsets(
    statement: StatementIndexRecord,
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
    matched_parts: list[StatementPart] = []
    for span in spans:
        overlap = span.overlap_with(selected_offsets)
        covered += overlap
        if overlap > 0:
            matched_parts.append(span.part)
    total = sum(span.length for span in spans)
    if total <= 0:
        raise DocumentSelectionInvariantError(
            "Statement index overlap candidate has no positive statement/proof "
            f"markdown span length for statement_index={statement.statement_index}."
        )
    return StatementSelectionMatch(
        statement=statement,
        coverage=covered / total,
        matched_parts=tuple(matched_parts),
        expanded_offsets=_expanded_offsets(spans),
    )


def _score_statement_by_line_regions(
    statement: StatementIndexRecord,
    *,
    selection_line_regions: list[AppLineRegion],
) -> StatementSelectionMatch | None:
    """Score statement coverage by line geometry when source offsets are absent."""
    spans = _statement_part_spans(statement)
    statement_regions = statement.line_regions
    proof_regions = statement.proof_line_regions
    all_regions = [*statement_regions, *proof_regions]
    if not all_regions:
        return None

    matched_parts: list[StatementPart] = []
    covered = 0
    statement_parts: tuple[
        tuple[StatementPart, list[AppLineRegion]],
        tuple[StatementPart, list[AppLineRegion]],
    ] = (("statement", statement_regions), ("proof", proof_regions))
    for part, regions in statement_parts:
        if any(
            _line_regions_overlap(selection_region, statement_region)
            for selection_region in selection_line_regions
            for statement_region in regions
        ):
            matched_parts.append(part)
        covered += sum(
            1
            for statement_region in regions
            if any(
                _line_regions_overlap(selection_region, statement_region)
                for selection_region in selection_line_regions
            )
        )

    return StatementSelectionMatch(
        statement=statement,
        coverage=covered / len(all_regions),
        matched_parts=tuple(matched_parts),
        expanded_offsets=_expanded_offsets(spans),
    )


def _line_regions_overlap(left: AppLineRegion, right: AppLineRegion) -> bool:
    left_key = left.identity_key
    right_key = right.identity_key
    # Stable line identities beat geometry overlap; bbox matching is only a
    # fallback for regions without persisted line identifiers.
    if left_key is not None and left_key == right_key:
        return True
    if left.page_index != right.page_index:
        return False
    left_rect = left.bbox_2d
    right_rect = right.bbox_2d
    if left_rect is None or right_rect is None:
        return False
    return bbox_overlap_ratio(left_rect, right_rect) > 0.15


def _merge_line_regions(
    statements: Iterable[StatementIndexRecord],
) -> list[AppLineRegion]:
    """Deduplicate statement/proof line regions in page and line order."""
    merged: list[AppLineRegion] = []
    seen: set[tuple[object, ...]] = set()
    for statement in statements:
        for region in [*statement.line_regions, *statement.proof_line_regions]:
            key = region.identity_key
            if key is None:
                key = ("bbox", region.page_index, region.bbox_2d or ())
            if key in seen:
                continue
            seen.add(key)
            merged.append(region)
    merged.sort(
        key=lambda item: (
            item.page_index,
            item.global_line_index
            if item.global_line_index is not None
            else item.line_index
            if item.line_index is not None
            else -1,
        )
    )
    return merged


def _statement_expansion_geometry_projection(
    line_regions: Iterable[AppLineRegion],
) -> tuple[
    list[int],
    list[MatchedBlocksByPage],
    list[SelectionResolvedPage] | None,
]:
    """Build response geometry from expanded statement line regions."""
    page_indices: set[int] = set()
    by_page: dict[int, set[int]] = {}
    pages: dict[int, list[SelectionResolvedRect]] = {}

    for region in line_regions:
        page_indices.add(region.page_index)
        if region.block_index is not None:
            by_page.setdefault(region.page_index, set()).add(region.block_index)

        rect = region.bbox_2d
        if rect is None:
            continue
        # Resolved pages reuse zero-based page indices and the same OCR bbox
        # coordinate space carried by AppLineRegion.
        x0, y0, x1, y1 = rect
        pages.setdefault(region.page_index, []).append(
            SelectionResolvedRect(x0=x0, y0=y0, x1=x1, y1=y1)
        )

    matched_blocks_by_page = [
        MatchedBlocksByPage(page_index=page_index, block_indices=tuple(sorted(blocks)))
        for page_index, blocks in sorted(by_page.items())
    ]
    resolved_pages = (
        [
            SelectionResolvedPage(page_index=page_index, rects=tuple(rects))
            for page_index, rects in sorted(pages.items())
        ]
        if pages
        else None
    )
    return sorted(page_indices), matched_blocks_by_page, resolved_pages
