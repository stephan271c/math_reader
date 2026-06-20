from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.selection.response_drafts import (
    ResolvedSelectionDraft,
    SelectionExpansionDraft,
    SelectionResolvedPage,
    SelectionResolvedRect,
    SelectionStatementDraft,
)
from app.region_geometry import AppLineRegion
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.context import statement_display_name
from app.statement_index.schemas import StatementCatalogRecord, StatementIndexRecord
from app.statement_index.service import StatementIndexService
from doc_processing.selection.resolution import MatchedBlocksByPage, SelectionOffsets

_STATEMENT_EXPANSION_THRESHOLD = 0.5


@dataclass(frozen=True, slots=True)
class _ScoredStatement:
    statement: StatementIndexRecord
    coverage: float
    matched_parts: list[str]
    expanded_offsets: SelectionOffsets


async def add_statement_context_to_selection(
    *,
    document_id: UUID,
    markdown_text: str,
    result: ResolvedSelectionDraft,
    session: AsyncSession,
) -> ResolvedSelectionDraft:
    start = result.source_offsets.start
    end = result.source_offsets.end

    if isinstance(start, int) and isinstance(end, int) and start < end:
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
        line_regions = result.line_regions
        if not line_regions:
            return result.with_updated_debug_metrics()
        service = StatementIndexService(session)
        candidates = await service.list_statement_details_by_document(
            document_id=document_id
        )
        scored = [
            _score_statement_by_line_regions(
                statement,
                selection_line_regions=line_regions,
            )
            for statement in candidates
        ]

    scored = [item for item in scored if item is not None and item.coverage > 0]
    if not scored:
        return result.with_updated_debug_metrics()

    statement_names_by_index = _catalog_names_by_index(
        await service.list_catalog_by_document(document_id=document_id)
    )

    expanded = [
        item
        for item in scored
        if item.coverage >= _STATEMENT_EXPANSION_THRESHOLD
        and item.expanded_offsets.has_valid_span
    ]
    result = _apply_statement_expansion(
        result=result,
        markdown_text=markdown_text,
        expanded=expanded,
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
                matched_parts=item.matched_parts,
                coverage=item.coverage,
            )
            for item in scored
        ],
    ).with_updated_debug_metrics()


def _apply_statement_expansion(
    *,
    result: ResolvedSelectionDraft,
    markdown_text: str,
    expanded: list[_ScoredStatement],
) -> ResolvedSelectionDraft:
    ranges = [
        (start, end)
        for item in expanded
        if isinstance((start := item.expanded_offsets.start), int)
        and isinstance((end := item.expanded_offsets.end), int)
    ]
    if not ranges:
        return result

    expand_start = min(start for start, _end in ranges)
    expand_end = max(end for _start, end in ranges)
    expanded_text = markdown_text[expand_start:expand_end].strip()
    expanded_offsets = SelectionOffsets(start=expand_start, end=expand_end)
    line_regions = _merge_line_regions(item.statement for item in expanded)
    expanded_statement_indices = [item.statement.statement_index for item in expanded]
    resolution_method = result.resolution_method
    if not resolution_method.endswith("_statement_expanded"):
        resolution_method = f"{resolution_method}_statement_expanded"
    debug_metrics = (
        result.debug_metrics.with_selection_state(
            text=expanded_text,
            offsets=expanded_offsets,
            final_resolution_method=resolution_method,
            statement_expanded=True,
            expanded_statement_indices=expanded_statement_indices,
        )
        if result.debug_metrics
        else None
    )

    return replace(
        result,
        text=expanded_text,
        source_offsets=expanded_offsets,
        line_regions=line_regions,
        matched_page_indices=_page_indices_from_line_regions(line_regions),
        matched_blocks_by_page=_blocks_by_page_from_line_regions(line_regions),
        resolved_pages=_selection_pages_from_line_regions(line_regions),
        selection_expansion=SelectionExpansionDraft(
            original_offsets=result.source_offsets,
            expanded_offsets=expanded_offsets,
            threshold=_STATEMENT_EXPANSION_THRESHOLD,
            expanded_statement_indices=expanded_statement_indices,
            expanded_statement_names=_statement_names(
                item.statement for item in expanded
            ),
        ),
        resolution_method=resolution_method,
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


def _catalog_names_by_index(
    catalog: Iterable[StatementCatalogRecord],
) -> dict[int, str]:
    return {
        statement.statement_index: statement.name
        for statement in catalog
        if statement.name
    }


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
) -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    statement_span = _statement_part_span(
        statement,
        part_name="statement",
        start=statement.markdown_start_offset,
        end=statement.markdown_end_offset,
    )
    if statement_span is not None:
        spans.append(statement_span)
    proof_span = _statement_part_span(
        statement,
        part_name="proof",
        start=statement.proof_markdown_start_offset,
        end=statement.proof_markdown_end_offset,
    )
    if proof_span is not None:
        spans.append(proof_span)
    return spans


def _statement_part_span(
    statement: StatementIndexRecord,
    *,
    part_name: str,
    start: object,
    end: object,
) -> tuple[str, int, int] | None:
    if start is None and end is None:
        return None
    field_prefix = (
        f"statement_index={statement.statement_index} {part_name} markdown span"
    )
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
    return part_name, start, end


def _expanded_offsets(spans: list[tuple[str, int, int]]) -> SelectionOffsets:
    if not spans:
        return SelectionOffsets(start=None, end=None)
    return SelectionOffsets(
        start=min(start for _part, start, _end in spans),
        end=max(end for _part, _start, end in spans),
    )


def _score_statement_by_offsets(
    statement: StatementIndexRecord,
    *,
    start: int,
    end: int,
) -> _ScoredStatement | None:
    spans = _statement_part_spans(statement)
    if not spans:
        return None
    covered = 0
    total = 0
    matched_parts: list[str] = []
    for part, part_start, part_end in spans:
        overlap = _span_overlap(start, end, part_start, part_end)
        covered += overlap
        total += part_end - part_start
        if overlap > 0:
            matched_parts.append(part)
    if total <= 0:
        return None
    return _ScoredStatement(
        statement=statement,
        coverage=covered / total,
        matched_parts=matched_parts,
        expanded_offsets=_expanded_offsets(spans),
    )


def _score_statement_by_line_regions(
    statement: StatementIndexRecord,
    *,
    selection_line_regions: list[AppLineRegion],
) -> _ScoredStatement | None:
    spans = _statement_part_spans(statement)
    statement_regions = statement.line_regions
    proof_regions = statement.proof_line_regions
    all_regions = [*statement_regions, *proof_regions]
    if not all_regions:
        return None

    matched_parts: list[str] = []
    covered = 0
    for part, regions in (("statement", statement_regions), ("proof", proof_regions)):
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

    return _ScoredStatement(
        statement=statement,
        coverage=covered / len(all_regions),
        matched_parts=matched_parts,
        expanded_offsets=_expanded_offsets(spans),
    )


def _line_region_key(region: AppLineRegion) -> tuple[object, ...] | None:
    return region.identity_key


def _line_regions_overlap(left: AppLineRegion, right: AppLineRegion) -> bool:
    left_key = _line_region_key(left)
    right_key = _line_region_key(right)
    if left_key is not None and left_key == right_key:
        return True
    if left.page_index != right.page_index:
        return False
    left_rect = _region_rect(left)
    right_rect = _region_rect(right)
    if left_rect is None or right_rect is None:
        return False
    return _rect_overlap_ratio(left_rect, right_rect) > 0.15


def _region_rect(region: AppLineRegion) -> tuple[float, float, float, float] | None:
    return region.bbox_2d


def _rect_overlap_ratio(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    lx0, ly0, lx1, ly1 = left
    rx0, ry0, rx1, ry1 = right
    ix0 = max(lx0, rx0)
    iy0 = max(ly0, ry0)
    ix1 = min(lx1, rx1)
    iy1 = min(ly1, ry1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    intersection = (ix1 - ix0) * (iy1 - iy0)
    left_area = max((lx1 - lx0) * (ly1 - ly0), 1e-6)
    right_area = max((rx1 - rx0) * (ry1 - ry0), 1e-6)
    return intersection / min(left_area, right_area)


def _merge_line_regions(
    statements: Iterable[StatementIndexRecord],
) -> list[AppLineRegion]:
    merged: list[AppLineRegion] = []
    seen: set[tuple[object, ...]] = set()
    for statement in statements:
        for region in [*statement.line_regions, *statement.proof_line_regions]:
            key = _line_region_key(region)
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


def _page_indices_from_line_regions(line_regions: Iterable[AppLineRegion]) -> list[int]:
    return sorted({region.page_index for region in line_regions})


def _blocks_by_page_from_line_regions(
    line_regions: Iterable[AppLineRegion],
) -> list[MatchedBlocksByPage]:
    by_page: dict[int, set[int]] = {}
    for region in line_regions:
        if region.block_index is not None:
            by_page.setdefault(region.page_index, set()).add(region.block_index)
    return [
        MatchedBlocksByPage(page_index=page_index, block_indices=tuple(sorted(blocks)))
        for page_index, blocks in sorted(by_page.items())
    ]


def _selection_pages_from_line_regions(
    line_regions: Iterable[AppLineRegion],
) -> list[SelectionResolvedPage] | None:
    pages: dict[int, list[SelectionResolvedRect]] = {}
    for region in line_regions:
        rect = _region_rect(region)
        if rect is None:
            continue
        x0, y0, x1, y1 = rect
        pages.setdefault(region.page_index, []).append(
            SelectionResolvedRect(x0=x0, y0=y0, x1=x1, y1=y1)
        )
    if not pages:
        return None
    return [
        SelectionResolvedPage(page_index=page_index, rects=tuple(rects))
        for page_index, rects in sorted(pages.items())
    ]
