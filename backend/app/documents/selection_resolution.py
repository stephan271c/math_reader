from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any, TypedDict
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.alignment import AlignmentIndexService
from app.documents.models import Document
from app.documents.schemas import ResolvedSelectionResponse, SelectionPageRequest
from app.region_geometry import AppLineRegion, line_regions_to_payload
from app.statement_index.context import statement_display_name
from app.statement_index.schemas import StatementCatalogRecord, StatementIndexRecord
from app.statement_index.service import StatementIndexService
from app.statement_index.types import (
    StatementMarkdownLocation,
    statement_markdown_location,
)
from doc_processing.selection.resolution import (
    MatchedBlocksByPage,
    SelectionLineRegion,
    SelectionOffsets,
    SelectionResolutionDebugMetrics,
    SelectionResolutionResult,
    resolve_from_alignment_index,
)

_STATEMENT_EXPANSION_THRESHOLD = 0.5


class ExpandedOffsets(TypedDict):
    start: int | None
    end: int | None


@dataclass(frozen=True, slots=True)
class SelectionExpansionDraft:
    original_offsets: SelectionOffsets
    expanded_offsets: SelectionOffsets
    threshold: float
    expanded_statement_indices: list[int]
    expanded_statement_names: list[str] = field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        return {
            "original_offsets": _offsets_payload(self.original_offsets),
            "expanded_offsets": _offsets_payload(self.expanded_offsets),
            "threshold": self.threshold,
            "expanded_statement_indices": self.expanded_statement_indices,
            "expanded_statement_names": self.expanded_statement_names,
        }


@dataclass(frozen=True, slots=True)
class SelectionDebugMetricsDraft:
    resolution_method: str
    final_resolution_method: str
    text_match_score: float
    raw_text_length: int
    resolved_text_length: int
    selected_line_count: int
    mapped_line_count: int
    raw_line_count: int
    selected_page_indices: list[int]
    preserved_raw_edges: bool
    fell_back_to_raw: bool
    partial_line_expanded: bool
    partial_line_expansion_count: int
    has_source_offsets: bool
    statement_expanded: bool
    expanded_statement_indices: list[int] | None = None

    @classmethod
    def from_resolution_metrics(
        cls,
        metrics: SelectionResolutionDebugMetrics,
    ) -> SelectionDebugMetricsDraft:
        return cls(
            resolution_method=metrics.resolution_method,
            final_resolution_method=metrics.final_resolution_method,
            text_match_score=metrics.text_match_score,
            raw_text_length=metrics.raw_text_length,
            resolved_text_length=metrics.resolved_text_length,
            selected_line_count=metrics.selected_line_count,
            mapped_line_count=metrics.mapped_line_count,
            raw_line_count=metrics.raw_line_count,
            selected_page_indices=list(metrics.selected_page_indices),
            preserved_raw_edges=metrics.preserved_raw_edges,
            fell_back_to_raw=metrics.fell_back_to_raw,
            partial_line_expanded=metrics.partial_line_expanded,
            partial_line_expansion_count=metrics.partial_line_expansion_count,
            has_source_offsets=metrics.has_source_offsets,
            statement_expanded=metrics.statement_expanded,
        )

    def with_selection_state(
        self,
        *,
        text: str,
        offsets: SelectionOffsets,
        final_resolution_method: str,
        statement_expanded: bool,
        expanded_statement_indices: list[int] | None = None,
    ) -> SelectionDebugMetricsDraft:
        return replace(
            self,
            final_resolution_method=final_resolution_method,
            statement_expanded=statement_expanded,
            resolved_text_length=len(text),
            has_source_offsets=offsets.has_valid_span,
            expanded_statement_indices=expanded_statement_indices
            if expanded_statement_indices is not None
            else self.expanded_statement_indices,
        )

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "resolution_method": self.resolution_method,
            "final_resolution_method": self.final_resolution_method,
            "text_match_score": self.text_match_score,
            "raw_text_length": self.raw_text_length,
            "resolved_text_length": self.resolved_text_length,
            "selected_line_count": self.selected_line_count,
            "mapped_line_count": self.mapped_line_count,
            "raw_line_count": self.raw_line_count,
            "selected_page_indices": self.selected_page_indices,
            "preserved_raw_edges": self.preserved_raw_edges,
            "fell_back_to_raw": self.fell_back_to_raw,
            "partial_line_expanded": self.partial_line_expanded,
            "partial_line_expansion_count": self.partial_line_expansion_count,
            "has_source_offsets": self.has_source_offsets,
            "statement_expanded": self.statement_expanded,
        }
        if self.expanded_statement_indices is not None:
            payload["expanded_statement_indices"] = self.expanded_statement_indices
        return payload


@dataclass(frozen=True, slots=True)
class SelectionStatementDraft:
    statement_index: int
    name: str
    statement_type: str | None
    author_label: str | None
    system_number: str | None
    labels: list[dict[str, str]]
    references: list[int]
    used_by: list[int]
    reference_names: list[str]
    used_by_names: list[str]
    matched_parts: list[str]
    coverage: float | None
    markdown_location: StatementMarkdownLocation
    proof_markdown_location: StatementMarkdownLocation

    def __post_init__(self) -> None:
        object.__setattr__(self, "labels", [dict(label) for label in self.labels])
        object.__setattr__(self, "references", list(self.references))
        object.__setattr__(self, "used_by", list(self.used_by))
        object.__setattr__(self, "reference_names", list(self.reference_names))
        object.__setattr__(self, "used_by_names", list(self.used_by_names))
        object.__setattr__(self, "matched_parts", list(self.matched_parts))
        object.__setattr__(self, "markdown_location", dict(self.markdown_location))
        object.__setattr__(
            self,
            "proof_markdown_location",
            dict(self.proof_markdown_location),
        )

    @classmethod
    def from_statement(
        cls,
        statement: StatementIndexRecord,
        *,
        statement_names_by_index: dict[int, str],
        matched_parts: list[str],
        coverage: float,
    ) -> SelectionStatementDraft:
        references = list(statement.references)
        used_by = list(statement.used_by)
        return cls(
            statement_index=statement.statement_index,
            name=statement_display_name(statement),
            statement_type=statement.statement_type,
            author_label=statement.author_label,
            system_number=statement.system_number,
            labels=[dict(label) for label in statement.labels],
            references=references,
            used_by=used_by,
            reference_names=_relationship_names(
                references,
                statement_names_by_index=statement_names_by_index,
            ),
            used_by_names=_relationship_names(
                used_by,
                statement_names_by_index=statement_names_by_index,
            ),
            matched_parts=list(matched_parts),
            coverage=coverage,
            markdown_location=statement_markdown_location(
                start_line=statement.markdown_start_line,
                end_line=statement.markdown_end_line,
                start_offset=statement.markdown_start_offset,
                end_offset=statement.markdown_end_offset,
            ),
            proof_markdown_location=statement_markdown_location(
                start_line=statement.proof_markdown_start_line,
                end_line=statement.proof_markdown_end_line,
                start_offset=statement.proof_markdown_start_offset,
                end_offset=statement.proof_markdown_end_offset,
            ),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "statement_index": self.statement_index,
            "name": self.name,
            "statement_type": self.statement_type,
            "author_label": self.author_label,
            "system_number": self.system_number,
            "labels": [dict(label) for label in self.labels],
            "references": list(self.references),
            "used_by": list(self.used_by),
            "reference_names": list(self.reference_names),
            "used_by_names": list(self.used_by_names),
            "matched_parts": list(self.matched_parts),
            "coverage": round(self.coverage, 4) if self.coverage is not None else None,
            "markdown_location": dict(self.markdown_location),
            "proof_markdown_location": dict(self.proof_markdown_location),
        }


@dataclass(frozen=True, slots=True)
class SelectionResolvedRect:
    x0: float
    y0: float
    x1: float
    y1: float

    def to_payload(self) -> dict[str, float]:
        return {
            "x0": self.x0,
            "y0": self.y0,
            "x1": self.x1,
            "y1": self.y1,
        }


@dataclass(frozen=True, slots=True)
class SelectionResolvedPage:
    page_index: int
    rects: tuple[SelectionResolvedRect, ...]

    def to_payload(self) -> dict[str, object]:
        return {
            "page_index": self.page_index,
            "rects": [rect.to_payload() for rect in self.rects],
        }


@dataclass(frozen=True, slots=True)
class ResolvedSelectionDraft:
    document_id: UUID
    text: str
    raw_pdf_text: str
    sentence_indices: list[int]
    source_offsets: SelectionOffsets
    matched_page_indices: list[int]
    line_regions: list[AppLineRegion]
    matched_blocks_by_page: list[MatchedBlocksByPage]
    text_match_score: float
    resolution_method: str
    statements: list[SelectionStatementDraft] = field(default_factory=list)
    selection_expansion: SelectionExpansionDraft | None = None
    resolved_pages: list[SelectionResolvedPage] | None = None
    debug_metrics: SelectionDebugMetricsDraft | None = None

    @classmethod
    def from_resolution_result(
        cls,
        *,
        document_id: UUID,
        result: SelectionResolutionResult,
    ) -> ResolvedSelectionDraft:
        return cls(
            document_id=document_id,
            text=result.text,
            raw_pdf_text=result.raw_pdf_text,
            sentence_indices=list(result.sentence_indices),
            source_offsets=result.source_offsets,
            matched_page_indices=list(result.matched_page_indices),
            line_regions=[
                app_region
                for region in result.line_regions
                if (app_region := _app_line_region_from_selection(region)) is not None
            ],
            matched_blocks_by_page=list(result.matched_blocks_by_page),
            text_match_score=result.text_match_score,
            resolution_method=result.resolution_method,
            debug_metrics=SelectionDebugMetricsDraft.from_resolution_metrics(
                result.debug_metrics
            ),
        ).with_updated_debug_metrics()

    def with_updated_debug_metrics(self) -> ResolvedSelectionDraft:
        if self.debug_metrics is None:
            return self
        return replace(
            self,
            debug_metrics=self.debug_metrics.with_selection_state(
                text=self.text,
                offsets=self.source_offsets,
                final_resolution_method=self.resolution_method,
                statement_expanded=self.debug_metrics.statement_expanded,
            ),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "text": self.text,
            "raw_pdf_text": self.raw_pdf_text,
            "sentence_indices": self.sentence_indices,
            "source_offsets": _offsets_payload(self.source_offsets),
            "matched_page_indices": self.matched_page_indices,
            "line_regions": line_regions_to_payload(self.line_regions),
            "matched_blocks_by_page": [
                _matched_blocks_payload(blocks)
                for blocks in self.matched_blocks_by_page
            ],
            "text_match_score": self.text_match_score,
            "resolution_method": self.resolution_method,
            "statements": [statement.to_payload() for statement in self.statements],
            "selection_expansion": self.selection_expansion.to_payload()
            if self.selection_expansion
            else None,
            "resolved_pages": [page.to_payload() for page in self.resolved_pages]
            if self.resolved_pages
            else None,
            "debug_metrics": self.debug_metrics.to_payload()
            if self.debug_metrics
            else None,
        }

    def to_response(self) -> ResolvedSelectionResponse:
        return ResolvedSelectionResponse(**self.to_payload())


@dataclass(frozen=True, slots=True)
class ScoredStatement:
    statement: StatementIndexRecord
    coverage: float
    matched_parts: list[str]
    expanded_offsets: ExpandedOffsets


class SelectionResolutionService:
    async def resolve_with_alignment(
        self,
        *,
        document: Document,
        pages: list[SelectionPageRequest],
        raw_text: str,
        session: AsyncSession,
    ) -> ResolvedSelectionResponse:
        """Resolve selection geometry, then optionally expand to statements."""
        artifact = document.artifact
        if artifact is None or artifact.ocr_markdown is None:
            raise ValueError(
                "resolve_with_alignment requires a document loaded for selection "
                "resolution"
            )
        if session is None:
            raise ValueError("resolve_with_alignment requires an AsyncSession")

        page_indices = {page.page_index for page in pages}
        alignment_pages = await AlignmentIndexService().get_current_page_shards(
            document=document,
            page_indices=page_indices,
            session=session,
        )

        result = resolve_from_alignment_index(
            alignment=_alignment_index_from_page_shards(alignment_pages),
            pages=pages,
            raw_text=raw_text,
            markdown_text=artifact.ocr_markdown,
        )
        if result is not None:
            # Statement expansion is post-processing. It never changes the
            # alignment index or the source-offset resolution policy itself.
            draft = ResolvedSelectionDraft.from_resolution_result(
                document_id=document.id,
                result=result,
            )
            draft = await self._with_statement_context(
                document=document,
                result=draft,
                session=session,
            )
            return draft.to_response()

        return self._raw_fallback(document.id, raw_text).to_response()

    async def _with_statement_context(
        self,
        *,
        document: Document,
        result: ResolvedSelectionDraft,
        session: AsyncSession,
    ) -> ResolvedSelectionDraft:
        artifact = document.artifact
        if artifact is None or artifact.ocr_markdown is None:
            raise ValueError(
                "_with_statement_context requires a document loaded for selection "
                "resolution"
            )
        markdown_text = artifact.ocr_markdown

        service = StatementIndexService(session)
        start = result.source_offsets.start
        end = result.source_offsets.end

        if isinstance(start, int) and isinstance(end, int) and start < end:
            candidates = await service.find_overlapping_offsets(
                document_id=document.id,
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
            candidates = await service.list_statement_details_by_document(
                document_id=document.id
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
            await service.list_catalog_by_document(document_id=document.id)
        )

        expanded = [
            item
            for item in scored
            if item.coverage >= _STATEMENT_EXPANSION_THRESHOLD
            and item.expanded_offsets["start"] is not None
            and item.expanded_offsets["end"] is not None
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
                    statement_names_by_index=statement_names_by_index,
                    matched_parts=item.matched_parts,
                    coverage=item.coverage,
                )
                for item in scored
            ],
        ).with_updated_debug_metrics()

    def _raw_fallback(self, document_id: UUID, raw_text: str) -> ResolvedSelectionDraft:
        return ResolvedSelectionDraft(
            document_id=document_id,
            text=raw_text,
            raw_pdf_text=raw_text,
            sentence_indices=[],
            source_offsets=SelectionOffsets(start=None, end=None),
            matched_page_indices=[],
            line_regions=[],
            matched_blocks_by_page=[],
            text_match_score=0.0,
            resolution_method="raw_pdf_text",
            debug_metrics=SelectionDebugMetricsDraft(
                resolution_method="raw_pdf_text",
                final_resolution_method="raw_pdf_text",
                text_match_score=0.0,
                raw_text_length=len(raw_text),
                resolved_text_length=len(raw_text),
                selected_line_count=0,
                mapped_line_count=0,
                raw_line_count=0,
                selected_page_indices=[],
                preserved_raw_edges=False,
                fell_back_to_raw=True,
                partial_line_expanded=False,
                partial_line_expansion_count=0,
                has_source_offsets=False,
                statement_expanded=False,
            ),
        )


def _alignment_index_from_page_shards(
    alignment_pages: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    return {
        "lines": [
            line
            for page in alignment_pages
            for line in page.get("lines", [])
            if isinstance(line, dict)
        ]
    }


def _apply_statement_expansion(
    *,
    result: ResolvedSelectionDraft,
    markdown_text: str,
    expanded: list[ScoredStatement],
) -> ResolvedSelectionDraft:
    ranges = [
        (start, end)
        for item in expanded
        if isinstance((start := item.expanded_offsets["start"]), int)
        and isinstance((end := item.expanded_offsets["end"]), int)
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


def _offsets_payload(offsets: SelectionOffsets) -> dict[str, int | None]:
    return {"start": offsets.start, "end": offsets.end}


def _app_line_region_from_selection(
    region: SelectionLineRegion,
) -> AppLineRegion | None:
    if region.page_index is None:
        return None
    return AppLineRegion(
        page_index=region.page_index,
        bbox_2d=region.bbox_2d,
        global_line_index=region.global_line_index,
        block_index=region.block_index,
        line_index=region.line_index,
    )


def _matched_blocks_payload(blocks: MatchedBlocksByPage) -> dict[str, object]:
    return {
        "page_index": blocks.page_index,
        "block_indices": list(blocks.block_indices),
    }


def _statement_names(statements: Iterable[StatementIndexRecord | None]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for statement in statements:
        if statement is None:
            continue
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
) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for pointer in pointers:
        name = statement_names_by_index.get(pointer)
        if not name or name in seen:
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
    if (
        isinstance(statement.markdown_start_offset, int)
        and isinstance(statement.markdown_end_offset, int)
        and statement.markdown_start_offset < statement.markdown_end_offset
    ):
        spans.append(
            (
                "statement",
                statement.markdown_start_offset,
                statement.markdown_end_offset,
            )
        )
    if (
        isinstance(statement.proof_markdown_start_offset, int)
        and isinstance(statement.proof_markdown_end_offset, int)
        and statement.proof_markdown_start_offset < statement.proof_markdown_end_offset
    ):
        spans.append(
            (
                "proof",
                statement.proof_markdown_start_offset,
                statement.proof_markdown_end_offset,
            )
        )
    return spans


def _expanded_offsets(spans: list[tuple[str, int, int]]) -> ExpandedOffsets:
    if not spans:
        return {"start": None, "end": None}
    return {
        "start": min(start for _part, start, _end in spans),
        "end": max(end for _part, _start, end in spans),
    }


def _score_statement_by_offsets(
    statement: StatementIndexRecord,
    *,
    start: int,
    end: int,
) -> ScoredStatement | None:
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
    return ScoredStatement(
        statement=statement,
        coverage=covered / total,
        matched_parts=matched_parts,
        expanded_offsets=_expanded_offsets(spans),
    )


def _score_statement_by_line_regions(
    statement: StatementIndexRecord,
    *,
    selection_line_regions: list[AppLineRegion],
) -> ScoredStatement | None:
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

    return ScoredStatement(
        statement=statement,
        coverage=covered / len(all_regions),
        matched_parts=matched_parts,
        expanded_offsets=_expanded_offsets(_statement_part_spans(statement)),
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
