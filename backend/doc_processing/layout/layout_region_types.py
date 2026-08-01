from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, TypedDict

from .artifacts.bbox_index import IndexedOcrBlock
from .artifacts.pdf_line_index import PdfLine, normalize_geometry_match_text

LineMatchMode = Literal["direct", "inferred"]
LINE_MATCH_MODES: tuple[LineMatchMode, ...] = ("direct", "inferred")
InferenceReason = Literal[
    "anchor_closure",
    "edge_match",
    "fuzzy_anchor",
    "gapped_edge",
    "anchor_interpolation",
]
InterpolationAnchorStatus = Literal["anchored", "unanchored"]
LineCandidateMode = Literal[
    "full",
    "compact_full",
    "prefix",
    "suffix",
    "gapped_edge",
    "fuzzy_full",
    "fuzzy_prefix",
    "fuzzy_suffix",
]
LineRegionSourceMode = LineCandidateMode | Literal["interpolated"]
GeometryRelation = Literal["contained", "overlap", "line_region"]
ContextEnvelopeKind = Literal[
    "core",
    "containing_sentence",
    "adjacent_sentences",
    "formula_environment",
    "ocr_block",
]
FragmentEvidenceKind = Literal[
    "authoritative_line_slices",
    "hybrid_core_envelope",
    "coarse",
]
GEOMETRY_RELATIONS: tuple[GeometryRelation, ...] = (
    "contained",
    "overlap",
    "line_region",
)


class OcrBlockRegion(TypedDict):
    page_index: int
    block_index: int
    global_block_index: int
    bbox_2d: list[float]
    polygon: list[list[float]]
    text_excerpt: str
    coordinate_space: Literal["ocr_1000"]


class PdfRegion(TypedDict):
    page_index: int
    bbox_2d: list[float]
    coordinate_space: Literal["pdf_page"]


class PdfBlockRegion(PdfRegion):
    page_index: int
    block_index: int
    global_block_index: int
    bbox_2d: list[float]
    polygon: list[list[float]]
    text_excerpt: str
    coordinate_space: Literal["pdf_page"]


class LineRegion(TypedDict, total=False):
    page_index: int
    block_index: int
    line_index: int
    global_line_index: int
    bbox_2d: list[float]
    text_excerpt: str
    match_mode: LineMatchMode
    inference_reason: InferenceReason | None
    interpolation_anchor_status: InterpolationAnchorStatus
    geometry_relation: GeometryRelation | str | None


BlockRegion = OcrBlockRegion | PdfBlockRegion
Region = BlockRegion | LineRegion


class LineMatchKind(NamedTuple):
    match_mode: LineMatchMode
    inference_reason: InferenceReason | None
    is_inferred: bool


@dataclass(frozen=True, slots=True)
class LineAssignmentEvidence:
    """Authoritative absolute Markdown ownership for one canonical PDF line."""

    global_line_index: int
    start: int
    end: int
    core_start: int
    core_end: int
    envelope_kind: ContextEnvelopeKind = "core"

    def __post_init__(self) -> None:
        if self.global_line_index < 0:
            raise ValueError("LineAssignmentEvidence requires a nonnegative line index")
        if self.start < 0 or self.start >= self.end:
            raise ValueError("LineAssignmentEvidence requires 0 <= start < end")
        if not (self.start <= self.core_start < self.core_end <= self.end):
            raise ValueError(
                "LineAssignmentEvidence core must be contained by its envelope"
            )


@dataclass(frozen=True, slots=True)
class DocumentFragmentSpan:
    """Markdown character span with OCR/PDF regions that explain its page geometry."""

    start: int
    end: int
    pdf_block_region: PdfBlockRegion | None
    ocr_block_region: OcrBlockRegion | None
    line_regions: tuple[LineRegion, ...]
    evidence_kind: FragmentEvidenceKind
    line_assignments: tuple[LineAssignmentEvidence, ...] = ()
    occurrence_core: TextSpanBounds | None = None
    envelope_kind: ContextEnvelopeKind = "core"

    def __post_init__(self) -> None:
        if self.evidence_kind == "authoritative_line_slices":
            if not self.line_assignments or self.occurrence_core is not None:
                raise ValueError(
                    "Authoritative fragments require line assignments and no shared core"
                )
            if any(
                assignment.start < self.start or assignment.end > self.end
                for assignment in self.line_assignments
            ):
                raise ValueError(
                    "Authoritative line assignments must be contained by the fragment"
                )
        elif self.evidence_kind == "hybrid_core_envelope":
            if self.occurrence_core is None or self.line_assignments:
                raise ValueError(
                    "Hybrid fragments require a shared occurrence core only"
                )
        elif self.line_assignments or self.occurrence_core is not None:
            raise ValueError("Coarse fragments cannot claim line-level evidence")
        if self.occurrence_core is not None and not (
            self.start
            <= self.occurrence_core.start
            < self.occurrence_core.end
            <= self.end
        ):
            raise ValueError(
                "DocumentFragmentSpan occurrence core must be contained by its envelope"
            )


@dataclass(frozen=True, slots=True)
class TextSpanBounds:
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.start >= self.end:
            raise ValueError("TextSpanBounds requires 0 <= start < end")


@dataclass(frozen=True, slots=True)
class TextDocumentFragmentSpan:
    start: int
    end: int
    ocr_block_region: OcrBlockRegion


@dataclass(frozen=True, slots=True)
class MarkdownBlockSpan:
    block: IndexedOcrBlock
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class CandidateLine:
    """PDF line plus spatial score used while aligning OCR blocks to rendered lines."""

    line: PdfLine
    group_index: int
    line_index_in_group: int
    spatial_score: float
    geometry_relation: str
    line_norm: str = ""
    line_tokens: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        line = self.line
        line_norm = self.line_norm or str(
            line.norm or normalize_geometry_match_text(line.text)
        )
        if line_norm != self.line_norm:
            object.__setattr__(self, "line_norm", line_norm)
        if not self.line_tokens:
            object.__setattr__(self, "line_tokens", tuple(line_norm.split()))


@dataclass(frozen=True, slots=True)
class QueryUnit:
    text: str
    norm: str


@dataclass(frozen=True, slots=True)
class LineSpanCandidate:
    line_offset: int
    token_start: int
    token_end: int
    raw_start: int
    raw_end: int
    score: float
    mode: LineCandidateMode


@dataclass(frozen=True, slots=True)
class AnchorCandidate:
    query_unit_index: int
    start_index: int
    end_index: int
    anchor_score: float
    match_score: dict[str, float]
    contained_line_count: int
    spatial_score: float


def _pdf_block_region_sort_key(region: PdfBlockRegion) -> tuple[int, int, int]:
    return (
        region["page_index"],
        region["global_block_index"],
        region["block_index"],
    )


def _pdf_region_sort_key(region: PdfRegion) -> tuple[int, tuple[float, ...]]:
    return (
        region["page_index"],
        tuple(region["bbox_2d"]),
    )


def _line_region_sort_key(region: LineRegion) -> tuple[int, int, int, int]:
    return (
        region.get("page_index", -1),
        region.get("global_line_index", -1),
        region.get("block_index", -1),
        region.get("line_index", -1),
    )


def block_to_ocr_region(block: IndexedOcrBlock) -> OcrBlockRegion:
    return {
        "page_index": block["page_index"],
        "block_index": block["block_index"],
        "global_block_index": block["global_block_index"],
        "bbox_2d": list(block["bbox_2d"]),
        "polygon": [list(point) for point in block["polygon"]],
        "text_excerpt": block["content"][:220],
        "coordinate_space": "ocr_1000",
    }


def line_to_region(
    line: PdfLine,
    *,
    match_mode: LineMatchMode | None = None,
    inference_reason: InferenceReason | None = None,
    geometry_relation: str | None = None,
) -> LineRegion:
    region: LineRegion = {
        "page_index": line.page_index,
        "block_index": line.block_index,
        "line_index": line.line_index,
        "global_line_index": line.global_line_index,
        "bbox_2d": line.bbox_2d.to_list(),
        "text_excerpt": line.text[:220],
    }
    if match_mode:
        region["match_mode"] = match_mode
    if inference_reason:
        region["inference_reason"] = inference_reason
    if geometry_relation:
        region["geometry_relation"] = geometry_relation
    return region


def merge_pdf_block_regions(
    region_groups: Iterable[Iterable[PdfBlockRegion]],
) -> list[PdfBlockRegion]:
    seen: set[tuple[Any, ...]] = set()
    merged: list[PdfBlockRegion] = []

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

    merged.sort(key=_pdf_block_region_sort_key)
    return merged


def merge_pdf_regions(
    region_groups: Iterable[Iterable[PdfRegion]],
) -> list[PdfRegion]:
    seen: set[tuple[Any, ...]] = set()
    merged: list[PdfRegion] = []

    for region_group in region_groups:
        for region in region_group:
            key = (
                region["page_index"],
                tuple(region["bbox_2d"]),
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(region)

    merged.sort(key=_pdf_region_sort_key)
    return merged


def merge_line_regions(
    region_groups: Iterable[Iterable[LineRegion]],
) -> list[LineRegion]:
    seen: set[tuple[Any, ...]] = set()
    merged: list[LineRegion] = []

    for region_group in region_groups:
        for region in region_group:
            key = (
                region.get("page_index"),
                region.get("block_index"),
                region.get("line_index"),
                region.get("global_line_index"),
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(region)

    merged.sort(key=_line_region_sort_key)
    return merged
