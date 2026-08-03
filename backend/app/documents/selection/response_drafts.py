"""App-owned drafts for resolved selection API responses.

These dataclasses detach doc-processing resolver output and statement-index
records before building ``ResolvedSelectionResponse``. Source offsets are
zero-based half-open markdown spans, and page indices remain zero-based PDF
page indices throughout the response shape.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast
from uuid import UUID

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.schemas import (
    ResolvedSelectionResponse,
    SelectionPageRead,
    SelectionRectRead,
    SelectionResolvePageRequest,
)
from app.documents.regions import AppLineRegion, line_regions_to_payload
from app.selection.contracts import SelectionOffsetRange
from app.statement_index.schemas import (
    StatementIndexRecord,
    statement_source_span_lines,
    statement_source_span_offsets,
)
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
from doc_processing.selection.raw_edge_policy import apply_raw_edge_policy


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
    policy: str = "majority_record"

    def to_payload(self) -> dict[str, Any]:
        return {
            "original_offsets": _offsets_payload(self.original_offsets),
            "expanded_offsets": _offsets_payload(self.expanded_offsets),
            "threshold": self.threshold,
            "policy": self.policy,
            "expanded_statement_indices": self.expanded_statement_indices,
            "expanded_statement_names": self.expanded_statement_names,
        }


@dataclass(frozen=True, slots=True)
class SelectionDebugMetricsDraft:
    """Small app overlay over the canonical resolver metrics.

    The resolver evidence is retained as one object. This layer owns only facts
    that can change during response post-processing, and ``to_payload`` keeps the
    temporary flat public contract used by API responses, stored chat metadata,
    and log sanitization.
    """

    resolution: SelectionResolutionDebugMetrics
    final_resolution_method: SelectionResolutionMethod
    resolved_text_length: int
    has_source_offsets: bool
    statement_expanded: bool
    expanded_statement_indices: list[int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.resolution, SelectionResolutionDebugMetrics):
            raise DocumentSelectionInvariantError(
                "SelectionDebugMetricsDraft.resolution must be canonical resolver metrics."
            )
        selection_resolution_method(
            self.resolution.resolution_method,
            field_name="SelectionDebugMetricsDraft.resolution_method",
        )
        object.__setattr__(
            self,
            "final_resolution_method",
            selection_resolution_method(
                self.final_resolution_method,
                field_name="SelectionDebugMetricsDraft.final_resolution_method",
            ),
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
            resolution=metrics,
            final_resolution_method=metrics.final_resolution_method,
            resolved_text_length=metrics.resolved_text_length,
            has_source_offsets=metrics.has_source_offsets,
            statement_expanded=False,
        )

    @property
    def resolution_method(self) -> SelectionResolutionMethod:
        return self.resolution.resolution_method

    @property
    def text_match_score(self) -> float:
        return self.resolution.text_match_score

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
        metrics = self.resolution
        payload: dict[str, Any] = {
            "resolution_method": metrics.resolution_method,
            "final_resolution_method": self.final_resolution_method,
            "text_match_score": metrics.text_match_score,
            "raw_text_length": metrics.raw_text_length,
            "resolved_text_length": self.resolved_text_length,
            "selected_line_count": metrics.selected_line_count,
            "mapped_line_count": metrics.mapped_line_count,
            "raw_line_count": metrics.raw_line_count,
            "selected_page_indices": list(metrics.selected_page_indices),
            "preserved_raw_edges": metrics.preserved_raw_edges,
            "fell_back_to_raw": metrics.fell_back_to_raw,
            "partial_line_expanded": metrics.partial_line_expanded,
            "partial_line_expansion_count": metrics.partial_line_expansion_count,
            "has_source_offsets": self.has_source_offsets,
            "statement_expanded": self.statement_expanded,
            "text_match_score_semantics": metrics.text_match_score_semantics,
            "raw_coverage": metrics.raw_coverage,
            "candidate_excess_token_count": metrics.candidate_excess_token_count,
            "candidate_excess_ratio": metrics.candidate_excess_ratio,
            "candidate_extra_token_budget": metrics.candidate_extra_token_budget,
            "unmatched_raw_only_at_edges": metrics.unmatched_raw_only_at_edges,
            "raw_edge_outcome_reason": metrics.raw_edge_outcome_reason,
            "ordered_correspondence_count": metrics.ordered_correspondence_count,
            "raw_edge_policy_id": metrics.raw_edge_policy_id,
            "normalization_profile_id": metrics.normalization_profile_id,
            "partial_line_outcome": metrics.partial_line_outcome,
            "partial_line_ambiguous": metrics.partial_line_ambiguous,
            "partial_line_genuinely_partial_width": (
                metrics.partial_line_genuinely_partial_width
            ),
            "inpainting_gap_count": metrics.inpainting_gap_count,
            "inpainting_accepted_gap_count": metrics.inpainting_accepted_gap_count,
            "inpainting_rejected_gap_count": metrics.inpainting_rejected_gap_count,
            "inpainting_crossing_gap_count": metrics.inpainting_crossing_gap_count,
            "inpainting_over_budget_gap_count": metrics.inpainting_over_budget_gap_count,
        }
        if self.expanded_statement_indices is not None:
            payload["expanded_statement_indices"] = self.expanded_statement_indices
        return payload


@dataclass(frozen=True, slots=True)
class SelectionStatementDraft:
    """App response projection for a statement overlapped by the selection."""

    statement_index: int
    name: str
    statement_type: str
    author_label: str | None
    system_number: str
    labels: list[dict[str, str]]
    references: list[int]
    used_by: list[int]
    reference_names: list[str]
    used_by_names: list[str]
    matched_parts: list[str]
    coverage: float | None
    markdown_location: StatementMarkdownLocation
    proof_markdown_location: StatementMarkdownLocation
    statement_coverage: float | None = None
    proof_coverage: float | None = None
    selection_precision: float | None = None
    coverage_method: str | None = None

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

    @property
    def record_coverage(self) -> float | None:
        """Flat-v1 alias; remove only with a versioned response migration."""
        return self.coverage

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
        statement_coverage: float = 0.0,
        proof_coverage: float = 0.0,
        selection_precision: float = 0.0,
        coverage_method: str = "offsets",
    ) -> SelectionStatementDraft:
        references = list(statement.references)
        used_by = list(statement.used_by)
        markdown_start_offset, markdown_end_offset = statement_source_span_offsets(
            statement.source_span
        )
        markdown_start_line, markdown_end_line = statement_source_span_lines(
            statement.source_span
        )
        proof_markdown_start_offset, proof_markdown_end_offset = (
            statement_source_span_offsets(statement.proof_source_span)
        )
        proof_markdown_start_line, proof_markdown_end_line = (
            statement_source_span_lines(statement.proof_source_span)
        )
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
                start_line=markdown_start_line,
                end_line=markdown_end_line,
                start_offset=markdown_start_offset,
                end_offset=markdown_end_offset,
            ),
            proof_markdown_location=statement_markdown_location(
                start_line=proof_markdown_start_line,
                end_line=proof_markdown_end_line,
                start_offset=proof_markdown_start_offset,
                end_offset=proof_markdown_end_offset,
            ),
            statement_coverage=statement_coverage,
            proof_coverage=proof_coverage,
            selection_precision=selection_precision,
            coverage_method=coverage_method,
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
            "statement_coverage": round(self.statement_coverage, 4)
            if self.statement_coverage is not None
            else None,
            "proof_coverage": round(self.proof_coverage, 4)
            if self.proof_coverage is not None
            else None,
            "record_coverage": round(self.record_coverage, 4)
            if self.record_coverage is not None
            else None,
            "selection_precision": round(self.selection_precision, 4)
            if self.selection_precision is not None
            else None,
            "coverage_method": self.coverage_method,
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

    @property
    def text_match_score(self) -> float:
        """Flat response compatibility field with its historical semantics."""
        return self.debug_metrics.text_match_score if self.debug_metrics else 0.0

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
            resolution_method=result.resolution_method,
            debug_metrics=SelectionDebugMetricsDraft.from_resolution_metrics(
                result.debug_metrics
            ),
        ).with_updated_debug_metrics()

    @classmethod
    def raw_fallback(cls, document_id: UUID, raw_text: str) -> ResolvedSelectionDraft:
        """Build an explicit raw-PDF-text fallback draft with empty mapping data."""
        resolution_metrics = SelectionResolutionDebugMetrics(
            resolution_method="raw_pdf_text",
            raw_text_length=len(raw_text),
            resolved_text_length=len(raw_text),
            selected_line_count=0,
            mapped_line_count=0,
            raw_line_count=0,
            selected_page_indices=(),
            partial_line_expanded=False,
            partial_line_expansion_count=0,
            has_source_offsets=False,
            raw_edge_policy=apply_raw_edge_policy(
                raw_text=raw_text,
                result_text="",
            ),
        )
        return cls(
            document_id=document_id,
            text=raw_text,
            raw_pdf_text=raw_text,
            sentence_indices=[],
            source_offsets=SelectionOffsets(start=None, end=None),
            matched_page_indices=[],
            line_regions=[],
            matched_blocks_by_page=[],
            resolution_method="raw_pdf_text",
            debug_metrics=SelectionDebugMetricsDraft.from_resolution_metrics(
                resolution_metrics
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
        """Return the complete internal resolution and diagnostic projection."""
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

    def to_response(
        self,
        *,
        fallback_pages: Sequence[SelectionResolvePageRequest],
    ) -> ResolvedSelectionResponse:
        """Project internal resolution state into the compact browser contract."""

        pages = self.resolved_pages or _pages_from_line_regions(self.line_regions)
        if not pages:
            pages = [
                SelectionResolvedPage(
                    page_index=page.page_index,
                    rects=tuple(
                        SelectionResolvedRect(
                            x0=rect.x0,
                            y0=rect.y0,
                            x1=rect.x1,
                            y1=rect.y1,
                        )
                        for rect in page.rects
                    ),
                )
                for page in fallback_pages
            ]
        return ResolvedSelectionResponse(
            document_id=self.document_id,
            text=self.text,
            pages=[
                SelectionPageRead(
                    page_index=page.page_index,
                    rects=[
                        SelectionRectRead(
                            x0=rect.x0,
                            y0=rect.y0,
                            x1=rect.x1,
                            y1=rect.y1,
                        )
                        for rect in page.rects
                    ],
                )
                for page in pages
            ],
            source_offsets=SelectionOffsetRange(
                start=self.source_offsets.start,
                end=self.source_offsets.end,
            ),
            sentence_indices=list(self.sentence_indices),
        )


def _offsets_payload(offsets: SelectionOffsets) -> dict[str, int | None]:
    return {"start": offsets.start, "end": offsets.end}


def _pages_from_line_regions(
    regions: Sequence[AppLineRegion],
) -> list[SelectionResolvedPage]:
    pages: dict[int, list[SelectionResolvedRect]] = {}
    for region in regions:
        if region.bbox_2d is None:
            continue
        x0, y0, x1, y1 = region.bbox_2d
        pages.setdefault(region.page_index, []).append(
            SelectionResolvedRect(x0=x0, y0=y0, x1=x1, y1=y1)
        )
    return [
        SelectionResolvedPage(page_index=page_index, rects=tuple(rects))
        for page_index, rects in sorted(pages.items())
    ]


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
