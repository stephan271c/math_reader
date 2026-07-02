"""App-owned drafts for resolved selection API responses.

These dataclasses detach doc-processing resolver output and statement-index
records before building ``ResolvedSelectionResponse``. Source offsets are
zero-based half-open markdown spans, and page indices remain zero-based PDF
page indices throughout the response shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, cast
from uuid import UUID

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.schemas import ResolvedSelectionResponse
from app.documents.regions import AppLineRegion, line_regions_to_payload
from app.statement_index.schemas import StatementIndexRecord
from app.statement_index.types import (
    StatementMarkdownLocation,
    statement_markdown_location,
)
from doc_processing.selection.resolution import (
    BaseSelectionResolutionMethod,
    MatchedBlocksByPage,
    SELECTION_RESOLUTION_METHODS,
    SelectionLineRegion,
    SelectionOffsets,
    SelectionResolutionDebugMetrics,
    SelectionResolutionMethod,
    SelectionResolutionResult,
)


def selection_resolution_method(
    value: object,
    *,
    field_name: str,
) -> SelectionResolutionMethod:
    """Validate response method strings against the resolver-owned vocabulary."""
    if value in SELECTION_RESOLUTION_METHODS:
        return cast(SelectionResolutionMethod, value)
    raise DocumentSelectionInvariantError(
        f"{field_name} must be a known selection resolution method; got {value!r}."
    )


_STATEMENT_EXPANDED_METHOD_BY_BASE: dict[
    BaseSelectionResolutionMethod, SelectionResolutionMethod
] = {
    "alignment": "alignment_statement_expanded",
    "alignment_mixed": "alignment_mixed_statement_expanded",
    "raw_pdf_text": "raw_pdf_text_statement_expanded",
}


def statement_expanded_resolution_method(
    method: SelectionResolutionMethod,
) -> SelectionResolutionMethod:
    """Record statement expansion without erasing the base resolution method."""
    if method in _STATEMENT_EXPANDED_METHOD_BY_BASE:
        return _STATEMENT_EXPANDED_METHOD_BY_BASE[
            cast(BaseSelectionResolutionMethod, method)
        ]
    raise DocumentSelectionInvariantError(
        "Statement expansion requires an unexpanded base resolution method; "
        f"got {method!r}."
    )


@dataclass(frozen=True, slots=True)
class SelectionExpansionDraft:
    """Response metadata for post-processing a selection to full statements."""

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
    """Selection debug metrics after app-level response post-processing."""

    resolution_method: SelectionResolutionMethod
    final_resolution_method: SelectionResolutionMethod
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

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "resolution_method",
            selection_resolution_method(
                self.resolution_method,
                field_name="SelectionDebugMetricsDraft.resolution_method",
            ),
        )
        object.__setattr__(
            self,
            "final_resolution_method",
            selection_resolution_method(
                self.final_resolution_method,
                field_name="SelectionDebugMetricsDraft.final_resolution_method",
            ),
        )
        object.__setattr__(
            self,
            "selected_page_indices",
            list(self.selected_page_indices),
        )
        if self.expanded_statement_indices is not None:
            object.__setattr__(
                self,
                "expanded_statement_indices",
                list(self.expanded_statement_indices),
            )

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
        final_resolution_method: SelectionResolutionMethod,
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
    """App response projection for a statement overlapped by the selection."""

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
        name: str,
        reference_names: list[str],
        used_by_names: list[str],
        matched_parts: list[str],
        coverage: float,
    ) -> SelectionStatementDraft:
        references = list(statement.references)
        used_by = list(statement.used_by)
        return cls(
            statement_index=statement.statement_index,
            name=name,
            statement_type=statement.statement_type,
            author_label=statement.author_label,
            system_number=statement.system_number,
            labels=[dict(label) for label in statement.labels],
            references=references,
            used_by=used_by,
            reference_names=list(reference_names),
            used_by_names=list(used_by_names),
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
    """Resolved selection rectangle in the OCR/alignment page coordinate space."""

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
    """Resolved rectangles grouped by zero-based PDF page index."""

    page_index: int
    rects: tuple[SelectionResolvedRect, ...]

    def to_payload(self) -> dict[str, object]:
        return {
            "page_index": self.page_index,
            "rects": [rect.to_payload() for rect in self.rects],
        }


@dataclass(frozen=True, slots=True)
class ResolvedSelectionDraft:
    """App-owned response draft assembled from resolver and statement context."""

    document_id: UUID
    text: str
    raw_pdf_text: str
    sentence_indices: list[int]
    source_offsets: SelectionOffsets
    matched_page_indices: list[int]
    line_regions: list[AppLineRegion]
    matched_blocks_by_page: list[MatchedBlocksByPage]
    text_match_score: float
    resolution_method: SelectionResolutionMethod
    statements: list[SelectionStatementDraft] = field(default_factory=list)
    selection_expansion: SelectionExpansionDraft | None = None
    resolved_pages: list[SelectionResolvedPage] | None = None
    debug_metrics: SelectionDebugMetricsDraft | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "resolution_method",
            selection_resolution_method(
                self.resolution_method,
                field_name="ResolvedSelectionDraft.resolution_method",
            ),
        )

    @classmethod
    def from_resolution_result(
        cls,
        *,
        document_id: UUID,
        result: SelectionResolutionResult,
    ) -> ResolvedSelectionDraft:
        """Project a resolver result into the stable app response draft shape."""
        return cls(
            document_id=document_id,
            text=result.text,
            raw_pdf_text=result.raw_pdf_text,
            sentence_indices=list(result.sentence_indices),
            source_offsets=result.source_offsets,
            matched_page_indices=list(result.matched_page_indices),
            line_regions=[
                _app_line_region_from_selection(region)
                for region in result.line_regions
            ],
            matched_blocks_by_page=list(result.matched_blocks_by_page),
            text_match_score=result.text_match_score,
            resolution_method=result.resolution_method,
            debug_metrics=SelectionDebugMetricsDraft.from_resolution_metrics(
                result.debug_metrics
            ),
        ).with_updated_debug_metrics()

    @classmethod
    def raw_fallback(cls, document_id: UUID, raw_text: str) -> ResolvedSelectionDraft:
        """Build an explicit raw-PDF-text fallback draft with empty mapping data."""
        return cls(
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
        """Return the exact payload shape accepted by ResolvedSelectionResponse."""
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


def _offsets_payload(offsets: SelectionOffsets) -> dict[str, int | None]:
    return {"start": offsets.start, "end": offsets.end}


def _app_line_region_from_selection(
    region: SelectionLineRegion,
) -> AppLineRegion:
    """Convert resolver line geometry into the app response region contract."""
    if region.page_index is None:
        raise DocumentSelectionInvariantError(
            "Resolved selection line region is missing page_index."
        )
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
