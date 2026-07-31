"""Mechanically hydrate persisted selection-alignment page shards.

Shard JSON is the durable boundary between the alignment builder, database rows,
and runtime selection resolution. Current read models reconstruct immutable
typed lines once, fail loudly for impossible stored data, and preserve markdown
offsets exactly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import InitVar, dataclass, field as dataclass_field
import math
from typing import Any, NotRequired, TypeGuard, TypedDict, cast

from doc_processing.layout.alignment.alignment_policy import (
    ALIGNMENT_NORMALIZATION_PROFILE_ID,
    ALIGNMENT_POLICY_ID,
    ALIGNMENT_POLICY_IMPLEMENTATION_VERSION,
    ALIGNMENT_POLICY_PROVENANCE_VERSION,
)
from doc_processing.layout.artifacts.pdf_line_index import PdfPageMetaPayload
from doc_processing.layout.artifacts.pdf_line_index import PDF_LINE_INDEX_VERSION
from doc_processing.layout.layout_region_types import (
    ContextEnvelopeKind,
    LineRegion,
    PdfRegion,
)
from doc_processing.selection.source_hashes import (
    AlignmentSourceHashes,
    AlignmentSourceHashesJson,
)
from doc_processing.text_spans import SpanOverlapIndex

ALIGNMENT_VERSION = 9
ALIGNMENT_SHARD_VERSION = 4

_ALIGNMENT_FRAGMENT_PROVENANCE_STAGES = frozenset(
    {
        "direct_or_compact_evidence",
        "fuzzy_or_approximate_evidence",
        "gapped_edge_recovery",
        "anchored_interpolation",
        "unanchored_interpolation",
        "final_multiline_split",
    }
)
_CONTEXT_ENVELOPE_KINDS = frozenset(
    {
        "core",
        "containing_sentence",
        "adjacent_sentences",
        "formula_environment",
        "ocr_block",
    }
)


class AlignmentShardInvariantError(ValueError):
    """Alignment shard data violated the stable shard contract."""


class AlignmentMarkdownOffsetsJson(TypedDict):
    start: int
    end: int


class AlignmentFragmentProvenanceJson(TypedDict):
    stages: list[str]
    unanchored_interpolation: bool


class AlignmentFragmentContextJson(TypedDict):
    core_markdown_offsets: AlignmentMarkdownOffsetsJson
    envelope_kind: ContextEnvelopeKind


class AlignmentFragmentJson(TypedDict):
    text: NotRequired[str]
    markdown_offsets: NotRequired[AlignmentMarkdownOffsetsJson]
    sentence_indices: NotRequired[list[int]]
    provenance: NotRequired[AlignmentFragmentProvenanceJson]
    context: NotRequired[AlignmentFragmentContextJson]


class AlignmentLineJson(TypedDict):
    page_index: int
    bbox_2d: list[float]
    global_line_index: int
    block_index: int
    line_index: int
    text: str
    markdown_fragments: NotRequired[list[AlignmentFragmentJson]]
    match_modes: NotRequired[list[str]]


class AlignmentBuildSummaryJson(TypedDict):
    line_count: int
    mapped_line_count: int


class AlignmentPageShardJson(TypedDict):
    version: int
    source_alignment_version: int
    alignment_policy_id: str
    alignment_policy_provenance_version: int
    alignment_policy_implementation_version: str
    normalization_profile_id: str
    pdf_line_index_version: int
    source_hashes: AlignmentSourceHashesJson
    page_index: int
    page: PdfPageMetaPayload
    lines: list[AlignmentLineJson]
    document_id: NotRequired[str]
    build_summary: NotRequired[AlignmentBuildSummaryJson]


@dataclass(frozen=True, slots=True)
class AlignmentFragmentReadModel:
    """Validated markdown fragment reference stored on an alignment line.

    Markdown offsets are zero-based half-open spans into OCR markdown; missing
    offsets mean the line is available only as raw PDF text.
    """

    text: str | None
    markdown_start: int | None
    markdown_end: int | None
    sentence_indices: tuple[int, ...]
    core_markdown_start: int | None = None
    core_markdown_end: int | None = None
    envelope_kind: ContextEnvelopeKind | None = None

    def __post_init__(self) -> None:
        if self.text is not None and not isinstance(self.text, str):
            raise AlignmentShardInvariantError(
                "AlignmentFragmentReadModel.text must be a string or None"
            )
        if (self.markdown_start is None) != (self.markdown_end is None):
            raise AlignmentShardInvariantError(
                "AlignmentFragmentReadModel markdown offsets must both be set or both be None"
            )
        if self.markdown_start is not None:
            if not _is_non_bool_int(self.markdown_start) or not _is_non_bool_int(
                self.markdown_end
            ):
                raise AlignmentShardInvariantError(
                    "AlignmentFragmentReadModel markdown offsets must be integers"
                )
            if self.markdown_start >= self.markdown_end:
                raise AlignmentShardInvariantError(
                    "AlignmentFragmentReadModel requires markdown_start < markdown_end"
                )
        if not isinstance(self.sentence_indices, tuple):
            raise AlignmentShardInvariantError(
                "AlignmentFragmentReadModel.sentence_indices must be a tuple"
            )
        if not all(_is_non_bool_int(item) for item in self.sentence_indices):
            raise AlignmentShardInvariantError(
                "AlignmentFragmentReadModel.sentence_indices must contain only integers"
            )
        context_values = (
            self.core_markdown_start,
            self.core_markdown_end,
            self.envelope_kind,
        )
        if any(value is not None for value in context_values):
            if any(value is None for value in context_values):
                raise AlignmentShardInvariantError(
                    "AlignmentFragmentReadModel context fields must be set together"
                )
            assert self.markdown_start is not None and self.markdown_end is not None
            assert self.core_markdown_start is not None
            assert self.core_markdown_end is not None
            if not (
                self.markdown_start
                <= self.core_markdown_start
                < self.core_markdown_end
                <= self.markdown_end
            ):
                raise AlignmentShardInvariantError(
                    "AlignmentFragmentReadModel core must be contained by its envelope"
                )
            if self.envelope_kind not in _CONTEXT_ENVELOPE_KINDS:
                raise AlignmentShardInvariantError(
                    "AlignmentFragmentReadModel envelope_kind is invalid"
                )


@dataclass(frozen=True, slots=True)
class AlignmentLineReadModel:
    """Validated line record consumed by selection resolution.

    Coordinates remain in PDF page space, while markdown fragments refer to the
    source OCR markdown by stable character offsets.
    """

    global_line_index: int
    page_index: int
    block_index: int
    line_index: int
    bbox_2d: tuple[float, float, float, float]
    text: str
    text_excerpt: str
    markdown_fragments: tuple[AlignmentFragmentReadModel, ...]
    match_modes: tuple[str, ...]

    def __post_init__(self) -> None:
        for field_name in (
            "global_line_index",
            "page_index",
            "block_index",
            "line_index",
        ):
            if not _is_non_bool_int(getattr(self, field_name)):
                raise AlignmentShardInvariantError(
                    f"AlignmentLineReadModel.{field_name} must be an integer"
                )
        if not isinstance(self.bbox_2d, tuple) or len(self.bbox_2d) != 4:
            raise AlignmentShardInvariantError(
                "AlignmentLineReadModel.bbox_2d must be a tuple of four finite numbers"
            )
        if not all(_is_finite_non_bool_number(item) for item in self.bbox_2d):
            raise AlignmentShardInvariantError(
                "AlignmentLineReadModel.bbox_2d must be a tuple of four finite numbers"
            )
        if not isinstance(self.text, str):
            raise AlignmentShardInvariantError(
                "AlignmentLineReadModel.text must be a string"
            )
        if not isinstance(self.text_excerpt, str):
            raise AlignmentShardInvariantError(
                "AlignmentLineReadModel.text_excerpt must be a string"
            )
        if not isinstance(self.markdown_fragments, tuple):
            raise AlignmentShardInvariantError(
                "AlignmentLineReadModel.markdown_fragments must be a tuple"
            )
        if not all(
            isinstance(fragment, AlignmentFragmentReadModel)
            for fragment in self.markdown_fragments
        ):
            raise AlignmentShardInvariantError(
                "AlignmentLineReadModel.markdown_fragments must contain only AlignmentFragmentReadModel"
            )
        if not isinstance(self.match_modes, tuple):
            raise AlignmentShardInvariantError(
                "AlignmentLineReadModel.match_modes must be a tuple"
            )
        if not all(isinstance(match_mode, str) for match_mode in self.match_modes):
            raise AlignmentShardInvariantError(
                "AlignmentLineReadModel.match_modes must contain only strings"
            )


@dataclass(frozen=True, slots=True)
class _IndexedAlignmentFragment:
    start: int
    end: int
    line: AlignmentLineReadModel


def _line_region_from_alignment_line(line: AlignmentLineReadModel) -> LineRegion:
    region: LineRegion = {
        "page_index": line.page_index,
        "block_index": line.block_index,
        "line_index": line.line_index,
        "global_line_index": line.global_line_index,
        "bbox_2d": list(line.bbox_2d),
        "text_excerpt": line.text_excerpt[:220],
        "geometry_relation": "line_region",
    }
    if "direct" in line.match_modes:
        region["match_mode"] = "direct"
    elif "inferred" in line.match_modes:
        region["match_mode"] = "inferred"
    return region


def _pdf_region_from_alignment_line(line: AlignmentLineReadModel) -> PdfRegion:
    return {
        "page_index": line.page_index,
        "bbox_2d": list(line.bbox_2d),
        "coordinate_space": "pdf_page",
    }


@dataclass(frozen=True, slots=True)
class SelectionAlignmentIndex:
    """Runtime markdown-span index over validated persisted alignment lines."""

    lines: tuple[AlignmentLineReadModel, ...]
    _fragment_span_index: SpanOverlapIndex[_IndexedAlignmentFragment] = dataclass_field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.lines, tuple):
            raise AlignmentShardInvariantError(
                "SelectionAlignmentIndex.lines must be a tuple"
            )
        if not all(isinstance(line, AlignmentLineReadModel) for line in self.lines):
            raise AlignmentShardInvariantError(
                "SelectionAlignmentIndex.lines must contain only AlignmentLineReadModel"
            )
        indexed_fragments: list[_IndexedAlignmentFragment] = []
        for line in self.lines:
            for fragment in line.markdown_fragments:
                if fragment.markdown_start is None or fragment.markdown_end is None:
                    continue
                indexed_fragments.append(
                    _IndexedAlignmentFragment(
                        start=fragment.markdown_start,
                        end=fragment.markdown_end,
                        line=line,
                    )
                )
        object.__setattr__(
            self,
            "_fragment_span_index",
            SpanOverlapIndex.build(indexed_fragments),
        )

    def lines_for_markdown_span(
        self,
        start: object,
        end: object,
    ) -> tuple[AlignmentLineReadModel, ...]:
        lines_by_position: dict[tuple[int, int], AlignmentLineReadModel] = {}
        for indexed_fragment in self._fragment_span_index.overlapping(start, end):
            line = indexed_fragment.line
            lines_by_position[(line.page_index, line.global_line_index)] = line
        return tuple(lines_by_position[key] for key in sorted(lines_by_position))

    def line_regions_for_markdown_span(
        self,
        start: object,
        end: object,
    ) -> tuple[LineRegion, ...]:
        return tuple(
            _line_region_from_alignment_line(line)
            for line in self.lines_for_markdown_span(start, end)
        )

    def pdf_regions_for_markdown_span(
        self,
        start: object,
        end: object,
    ) -> tuple[PdfRegion, ...]:
        return tuple(
            _pdf_region_from_alignment_line(line)
            for line in self.lines_for_markdown_span(start, end)
        )

    def regions_for_markdown_span(
        self,
        start: object,
        end: object,
    ) -> tuple[tuple[PdfRegion, ...], tuple[LineRegion, ...]]:
        lines = self.lines_for_markdown_span(start, end)
        return (
            tuple(_pdf_region_from_alignment_line(line) for line in lines),
            tuple(_line_region_from_alignment_line(line) for line in lines),
        )

    @classmethod
    def from_page_shards(
        cls,
        shards: Sequence[AlignmentPageShard],
    ) -> SelectionAlignmentIndex:
        lines: list[AlignmentLineReadModel] = []
        for shard in shards:
            if not isinstance(shard, AlignmentPageShard):
                raise AlignmentShardInvariantError(
                    "SelectionAlignmentIndex.from_page_shards requires "
                    "AlignmentPageShard instances"
                )
            lines.extend(shard.lines)
        return cls(lines=tuple(lines))


@dataclass(frozen=True, slots=True)
class AlignmentPageSummary:
    """Summary columns materialized on alignment rows, independent of shard JSON."""

    page_index: int
    mapped_line_count: int
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    confidence: str | None

    def __post_init__(self) -> None:
        _require_non_bool_int(self.page_index, "alignment page_index")
        _require_non_bool_int(
            self.mapped_line_count,
            "alignment mapped_line_count",
        )
        if self.mapped_line_count < 0:
            raise AlignmentShardInvariantError(
                "alignment mapped_line_count must be non-negative"
            )
        context = f"current alignment page {self.page_index} summary"
        values = {
            "markdown_start_offset": self.markdown_start_offset,
            "markdown_end_offset": self.markdown_end_offset,
            "markdown_start_line": self.markdown_start_line,
            "markdown_end_line": self.markdown_end_line,
        }
        if self.mapped_line_count == 0:
            if (
                any(value is not None for value in values.values())
                or self.confidence is not None
            ):
                raise AlignmentShardInvariantError(
                    f"{context} requires empty markdown bounds and confidence "
                    "when no lines are mapped"
                )
            return

        if not all(value is not None for value in values.values()):
            raise AlignmentShardInvariantError(
                f"{context} requires complete markdown offsets and line bounds"
            )
        for field, value in values.items():
            if not _is_non_bool_int(value):
                raise AlignmentShardInvariantError(f"{context}.{field} must be an int")
        assert self.markdown_start_offset is not None
        assert self.markdown_end_offset is not None
        assert self.markdown_start_line is not None
        assert self.markdown_end_line is not None
        if self.markdown_start_offset >= self.markdown_end_offset:
            raise AlignmentShardInvariantError(
                f"{context} requires markdown_start_offset < markdown_end_offset"
            )
        if self.markdown_start_line < 1 or self.markdown_end_line < 1:
            raise AlignmentShardInvariantError(
                f"{context} requires positive markdown line bounds"
            )
        if self.markdown_start_line > self.markdown_end_line:
            raise AlignmentShardInvariantError(
                f"{context} requires markdown_start_line <= markdown_end_line"
            )
        if self.confidence not in {"high", "medium"}:
            raise AlignmentShardInvariantError(
                f"{context}.confidence must be high or medium"
            )

    @property
    def is_mapped(self) -> bool:
        return self.markdown_start_offset is not None


@dataclass(frozen=True, slots=True)
class AlignmentPageShard:
    """Alignment page shard plus its mechanically hydrated immutable lines.

    Row fields and JSON payload must agree on page, source hashes, alignment
    version, and mapped-line counts. Stored shards hydrate each line exactly
    once, including markdown bounds, before the typed lines are exposed.
    """

    page_index: int
    alignment_json: AlignmentPageShardJson
    source_hashes: AlignmentSourceHashes
    pdf_line_count: int
    mapped_line_count: int
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    confidence: str | None
    markdown_text: InitVar[str | None] = None
    lines: tuple[AlignmentLineReadModel, ...] = dataclass_field(
        init=False,
        repr=False,
    )

    def __post_init__(self, markdown_text: str | None) -> None:
        _require_non_bool_int(self.page_index, "alignment page_index")
        if not isinstance(self.source_hashes, AlignmentSourceHashes):
            raise TypeError(
                "AlignmentPageShard.source_hashes must be AlignmentSourceHashes."
            )
        _require_non_bool_int(self.pdf_line_count, "alignment pdf_line_count")
        _require_non_bool_int(
            self.mapped_line_count,
            "alignment mapped_line_count",
        )
        if self.pdf_line_count < 0 or self.mapped_line_count < 0:
            raise AlignmentShardInvariantError(
                "alignment line counts must be non-negative"
            )
        if self.mapped_line_count > self.pdf_line_count:
            raise AlignmentShardInvariantError(
                "alignment mapped_line_count cannot exceed pdf_line_count"
            )

        object.__setattr__(
            self,
            "lines",
            _hydrate_current_page_shard_lines(
                self.alignment_json,
                page_index=self.page_index,
                source_hashes=self.source_hashes,
                pdf_line_count=self.pdf_line_count,
                mapped_line_count=self.mapped_line_count,
                markdown_text=markdown_text,
            ),
        )
        AlignmentPageSummary(
            page_index=self.page_index,
            mapped_line_count=self.mapped_line_count,
            markdown_start_offset=self.markdown_start_offset,
            markdown_end_offset=self.markdown_end_offset,
            markdown_start_line=self.markdown_start_line,
            markdown_end_line=self.markdown_end_line,
            confidence=self.confidence,
        )

    @property
    def alignment_version(self) -> int:
        version = self.alignment_json.get("source_alignment_version")
        assert isinstance(version, int) and not isinstance(version, bool)
        return version

    @property
    def is_mapped(self) -> bool:
        return self.summary.is_mapped

    @property
    def summary(self) -> AlignmentPageSummary:
        return AlignmentPageSummary(
            page_index=self.page_index,
            mapped_line_count=self.mapped_line_count,
            markdown_start_offset=self.markdown_start_offset,
            markdown_end_offset=self.markdown_end_offset,
            markdown_start_line=self.markdown_start_line,
            markdown_end_line=self.markdown_end_line,
            confidence=self.confidence,
        )

    @classmethod
    def from_stored_fields(
        cls,
        *,
        page_index: int,
        alignment_version: int,
        source_ocr_markdown_sha256: str | None,
        source_ocr_blocks_sha256: str | None,
        source_pdf_sha256: str | None,
        pdf_line_count: int,
        mapped_line_count: int,
        markdown_start_offset: int | None,
        markdown_end_offset: int | None,
        markdown_start_line: int | None,
        markdown_end_line: int | None,
        confidence: str | None,
        alignment_json: dict[str, Any],
        markdown_text: str | None = None,
    ) -> AlignmentPageShard:
        try:
            source_hashes = AlignmentSourceHashes(
                ocr_markdown_sha256=_required_stored_source_hash(
                    source_ocr_markdown_sha256,
                    field_name="source_ocr_markdown_sha256",
                    page_index=page_index,
                ),
                ocr_blocks_sha256=_required_stored_source_hash(
                    source_ocr_blocks_sha256,
                    field_name="source_ocr_blocks_sha256",
                    page_index=page_index,
                ),
                source_pdf_sha256=_required_stored_source_hash(
                    source_pdf_sha256,
                    field_name="source_pdf_sha256",
                    page_index=page_index,
                ),
            )
        except ValueError as exc:
            raise AlignmentShardInvariantError(str(exc)) from exc
        shard = cls(
            page_index=page_index,
            alignment_json=cast(AlignmentPageShardJson, alignment_json),
            source_hashes=source_hashes,
            pdf_line_count=pdf_line_count,
            mapped_line_count=mapped_line_count,
            markdown_start_offset=markdown_start_offset,
            markdown_end_offset=markdown_end_offset,
            markdown_start_line=markdown_start_line,
            markdown_end_line=markdown_end_line,
            confidence=confidence,
            markdown_text=markdown_text,
        )
        if shard.alignment_version != alignment_version:
            raise AlignmentShardInvariantError(
                f"current alignment page {page_index} alignment_version must match "
                "alignment_json.source_alignment_version"
            )
        return shard


def _required_stored_source_hash(
    value: str | None,
    *,
    field_name: str,
    page_index: int,
) -> str:
    if value is None:
        raise AlignmentShardInvariantError(
            f"current alignment page {page_index} {field_name} must be present"
        )
    return value


def _hydrate_current_page_shard_lines(
    shard: object,
    *,
    page_index: int,
    source_hashes: AlignmentSourceHashes,
    pdf_line_count: int,
    mapped_line_count: int,
    markdown_text: str | None,
) -> tuple[AlignmentLineReadModel, ...]:
    if not isinstance(shard, dict):
        raise AlignmentShardInvariantError(
            f"current alignment page {page_index} alignment_json must be a mapping"
        )
    shard_version = shard.get("version")
    _require_non_bool_int(
        shard_version,
        f"current alignment page {page_index} alignment_json.version",
    )
    if shard_version != ALIGNMENT_SHARD_VERSION:
        raise AlignmentShardInvariantError(
            f"current alignment page {page_index} alignment_json.version "
            f"must be {ALIGNMENT_SHARD_VERSION}"
        )
    version = shard.get("source_alignment_version")
    _require_non_bool_int(
        version,
        f"current alignment page {page_index} alignment_json.source_alignment_version",
    )
    if version != ALIGNMENT_VERSION:
        raise AlignmentShardInvariantError(
            f"current alignment page {page_index} alignment_json.source_alignment_version "
            f"must be {ALIGNMENT_VERSION}"
        )
    policy_value = shard.get("alignment_policy_id")
    if policy_value != ALIGNMENT_POLICY_ID:
        raise AlignmentShardInvariantError(
            f"current alignment page {page_index} "
            "alignment_json.alignment_policy_id must identify the canonical strategy"
        )
    policy_provenance_version = shard.get("alignment_policy_provenance_version")
    _require_non_bool_int(
        policy_provenance_version,
        f"current alignment page {page_index} "
        "alignment_json.alignment_policy_provenance_version",
    )
    if policy_provenance_version != ALIGNMENT_POLICY_PROVENANCE_VERSION:
        raise AlignmentShardInvariantError(
            f"current alignment page {page_index} "
            "alignment_json.alignment_policy_provenance_version "
            f"must be {ALIGNMENT_POLICY_PROVENANCE_VERSION}"
        )
    implementation_version = shard.get("alignment_policy_implementation_version")
    if implementation_version != ALIGNMENT_POLICY_IMPLEMENTATION_VERSION:
        raise AlignmentShardInvariantError(
            f"current alignment page {page_index} "
            "alignment_json.alignment_policy_implementation_version is stale"
        )
    normalization_profile_id = shard.get("normalization_profile_id")
    if normalization_profile_id != ALIGNMENT_NORMALIZATION_PROFILE_ID:
        raise AlignmentShardInvariantError(
            f"current alignment page {page_index} "
            "alignment_json.normalization_profile_id is stale"
        )
    pdf_line_index_version = shard.get("pdf_line_index_version")
    _require_non_bool_int(
        pdf_line_index_version,
        f"current alignment page {page_index} alignment_json.pdf_line_index_version",
    )
    if pdf_line_index_version != PDF_LINE_INDEX_VERSION:
        raise AlignmentShardInvariantError(
            f"current alignment page {page_index} "
            f"alignment_json.pdf_line_index_version must be {PDF_LINE_INDEX_VERSION}"
        )
    shard_hashes = shard.get("source_hashes")
    if shard_hashes != source_hashes.as_alignment_json():
        raise AlignmentShardInvariantError(
            f"current alignment page {page_index} alignment_json.source_hashes "
            "must match row source hashes"
        )
    lines = shard.get("lines")
    if not isinstance(lines, list):
        raise AlignmentShardInvariantError(
            f"current alignment page {page_index} alignment_json.lines must be a list"
        )
    shard_page_index = shard.get("page_index")
    _require_non_bool_int(
        shard_page_index,
        f"current alignment page {page_index} alignment_json.page_index",
    )
    if shard_page_index != page_index:
        raise AlignmentShardInvariantError(
            f"current alignment page {page_index} alignment_json.page_index "
            "must match row page_index"
        )
    _validate_alignment_page_meta(shard.get("page"), page_index=page_index)
    hydrated_lines: list[AlignmentLineReadModel] = []
    actual_mapped_line_count = 0
    for line_offset, line in enumerate(lines):
        line_context = f"current alignment page {page_index} line {line_offset}"
        parsed = parse_alignment_line_read_model(
            line,
            line_context=line_context,
            markdown_text=markdown_text,
            error_cls=AlignmentShardInvariantError,
        )
        if parsed.page_index != page_index:
            raise AlignmentShardInvariantError(
                f"current alignment page {page_index} line {line_offset}.page_index "
                "must match row page_index"
            )
        line_is_mapped = any(
            fragment.markdown_start is not None
            for fragment in parsed.markdown_fragments
        )
        if line_is_mapped:
            actual_mapped_line_count += 1
        hydrated_lines.append(parsed)
    if len(lines) != pdf_line_count:
        raise AlignmentShardInvariantError(
            f"current alignment page {page_index} pdf_line_count must match "
            "alignment_json.lines"
        )
    if actual_mapped_line_count != mapped_line_count:
        raise AlignmentShardInvariantError(
            f"current alignment page {page_index} mapped_line_count must match "
            "alignment_json.lines"
        )
    return tuple(hydrated_lines)


def _validate_alignment_page_meta(page: object, *, page_index: int) -> None:
    context = f"current alignment page {page_index} alignment_json.page"
    if not isinstance(page, dict):
        raise AlignmentShardInvariantError(f"{context} must be a mapping")
    page_meta_index = page.get("page_index")
    _require_non_bool_int(page_meta_index, f"{context}.page_index")
    if page_meta_index != page_index:
        raise AlignmentShardInvariantError(
            f"{context}.page_index must match row page_index"
        )
    for field_name in ("width", "height"):
        value = page.get(field_name)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
        ):
            raise AlignmentShardInvariantError(
                f"{context}.{field_name} must be a finite number"
            )


def parse_alignment_line_read_models(
    value: object,
    *,
    markdown_text: str | None,
    error_cls: type[ValueError] = AlignmentShardInvariantError,
    context: str = "alignment.lines",
) -> tuple[AlignmentLineReadModel, ...]:
    if not isinstance(value, list):
        raise error_cls(f"{context} must be a list.")
    if not value:
        return ()
    return tuple(
        parse_alignment_line_read_model(
            item,
            line_context=f"{context}[{line_offset}]",
            markdown_text=markdown_text,
            error_cls=error_cls,
        )
        for line_offset, item in enumerate(value)
    )


def parse_alignment_line_read_model(
    value: object,
    *,
    line_context: str,
    markdown_text: str | None,
    error_cls: type[ValueError] = AlignmentShardInvariantError,
) -> AlignmentLineReadModel:
    if not isinstance(value, dict):
        raise error_cls(f"{line_context} must be a mapping.")
    page_index = _required_read_model_int(
        value.get("page_index"),
        f"{line_context}.page_index",
        error_cls=error_cls,
    )
    bbox = _required_read_model_bbox(
        value.get("bbox_2d"),
        f"{line_context}.bbox_2d",
        error_cls=error_cls,
    )
    text = cast(str, value.get("text"))
    try:
        return AlignmentLineReadModel(
            global_line_index=_required_read_model_int(
                value.get("global_line_index"),
                f"{line_context}.global_line_index",
                error_cls=error_cls,
            ),
            page_index=page_index,
            block_index=_required_read_model_int(
                value.get("block_index"),
                f"{line_context}.block_index",
                error_cls=error_cls,
            ),
            line_index=_required_read_model_int(
                value.get("line_index"),
                f"{line_context}.line_index",
                error_cls=error_cls,
            ),
            bbox_2d=bbox,
            text=text,
            text_excerpt=text,
            markdown_fragments=_parse_alignment_fragment_read_models(
                value.get("markdown_fragments", []),
                line_context=line_context,
                markdown_text=markdown_text,
                error_cls=error_cls,
            ),
            match_modes=_optional_read_model_string_list(
                value.get("match_modes", []),
                f"{line_context}.match_modes",
                error_cls=error_cls,
            ),
        )
    except AlignmentShardInvariantError as exc:
        raise error_cls(f"{line_context}: {exc}") from exc


def _parse_alignment_fragment_read_models(
    value: object,
    *,
    line_context: str,
    markdown_text: str | None,
    error_cls: type[ValueError],
) -> tuple[AlignmentFragmentReadModel, ...]:
    if not isinstance(value, list):
        raise error_cls(f"{line_context}.markdown_fragments must be a list.")
    fragments: list[AlignmentFragmentReadModel] = []
    for fragment_offset, item in enumerate(value):
        if line_context.startswith("alignment.lines"):
            fragment_context = f"{line_context}.markdown_fragments[{fragment_offset}]"
        else:
            fragment_context = f"{line_context} fragment {fragment_offset}"
        if not isinstance(item, dict):
            raise error_cls(f"{fragment_context} must be a mapping.")
        offsets = (
            _parse_fragment_offsets(
                item["markdown_offsets"],
                f"{fragment_context}.markdown_offsets",
                markdown_text=markdown_text,
                error_cls=error_cls,
            )
            if "markdown_offsets" in item
            else None
        )
        text = item.get("text")
        if "provenance" in item:
            _validate_fragment_provenance(
                item["provenance"],
                context=f"{fragment_context}.provenance",
                error_cls=error_cls,
            )
        context = _parse_fragment_context(
            item.get("context"),
            envelope_offsets=offsets,
            context=f"{fragment_context}.context",
            markdown_text=markdown_text,
            error_cls=error_cls,
        )
        try:
            fragments.append(
                AlignmentFragmentReadModel(
                    text=text,
                    markdown_start=offsets[0] if offsets is not None else None,
                    markdown_end=offsets[1] if offsets is not None else None,
                    sentence_indices=_optional_read_model_int_list(
                        item.get("sentence_indices", []),
                        f"{fragment_context}.sentence_indices",
                        error_cls=error_cls,
                    ),
                    core_markdown_start=(context[0] if context is not None else None),
                    core_markdown_end=(context[1] if context is not None else None),
                    envelope_kind=(context[2] if context is not None else None),
                )
            )
        except AlignmentShardInvariantError as exc:
            raise error_cls(f"{fragment_context}: {exc}") from exc
    return tuple(fragments)


def _parse_fragment_context(
    value: object,
    *,
    envelope_offsets: tuple[int, int] | None,
    context: str,
    markdown_text: str | None,
    error_cls: type[ValueError],
) -> tuple[int, int, ContextEnvelopeKind] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise error_cls(f"{context} must be a mapping.")
    if envelope_offsets is None:
        raise error_cls(f"{context} requires envelope markdown offsets.")
    core = _parse_fragment_offsets(
        value.get("core_markdown_offsets"),
        f"{context}.core_markdown_offsets",
        markdown_text=markdown_text,
        error_cls=error_cls,
    )
    if not (envelope_offsets[0] <= core[0] < core[1] <= envelope_offsets[1]):
        raise error_cls(f"{context} core must be contained by markdown_offsets.")
    envelope_kind = value.get("envelope_kind")
    if envelope_kind not in _CONTEXT_ENVELOPE_KINDS:
        raise error_cls(f"{context}.envelope_kind is invalid.")
    return cast(
        tuple[int, int, ContextEnvelopeKind],
        (core[0], core[1], envelope_kind),
    )


def _validate_fragment_provenance(
    value: object,
    *,
    context: str,
    error_cls: type[ValueError],
) -> None:
    if not isinstance(value, dict):
        raise error_cls(f"{context} must be a mapping.")
    stages = value.get("stages")
    if not isinstance(stages, list) or not all(
        isinstance(stage, str) and stage in _ALIGNMENT_FRAGMENT_PROVENANCE_STAGES
        for stage in stages
    ):
        raise error_cls(f"{context}.stages contains an unknown provenance stage.")
    unanchored_interpolation = value.get("unanchored_interpolation")
    if not isinstance(unanchored_interpolation, bool):
        raise error_cls(f"{context}.unanchored_interpolation must be a boolean.")
    if unanchored_interpolation != ("unanchored_interpolation" in stages):
        raise error_cls(
            f"{context}.unanchored_interpolation must agree with provenance stages."
        )


def _parse_fragment_offsets(
    value: object,
    context: str,
    *,
    markdown_text: str | None,
    error_cls: type[ValueError],
) -> tuple[int, int]:
    if not isinstance(value, dict):
        raise error_cls(f"{context} must be a mapping.")
    start = value.get("start")
    end = value.get("end")
    if not _is_non_bool_int(start) or not _is_non_bool_int(end):
        raise error_cls(f"{context} must contain integer start and end.")
    if start < 0:
        raise error_cls(f"{context} must satisfy 0 <= start < end.")
    if start >= end:
        raise error_cls(f"{context} must satisfy start < end.")
    if markdown_text is not None and end > len(markdown_text):
        raise error_cls(f"{context} must satisfy 0 <= start < end <= markdown length.")
    return start, end


def _required_read_model_int(
    value: object,
    context: str,
    *,
    error_cls: type[ValueError],
) -> int:
    if not _is_non_bool_int(value):
        raise error_cls(f"{context} must be an integer.")
    return value


def _required_read_model_bbox(
    value: object,
    context: str,
    *,
    error_cls: type[ValueError],
) -> tuple[float, float, float, float]:
    if not isinstance(value, list) or len(value) != 4:
        raise error_cls(f"{context} must be a list of four finite numbers.")
    values: list[float] = []
    for item in value:
        if not _is_finite_non_bool_number(item):
            raise error_cls(f"{context} must be a list of four finite numbers.")
        values.append(float(item))
    return values[0], values[1], values[2], values[3]


def _optional_read_model_string_list(
    value: object,
    context: str,
    *,
    error_cls: type[ValueError],
) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise error_cls(f"{context} must be a list.")
    for item in value:
        if not isinstance(item, str):
            raise error_cls(f"{context} must contain only strings.")
    return tuple(value)


def _optional_read_model_int_list(
    value: object,
    context: str,
    *,
    error_cls: type[ValueError],
) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise error_cls(f"{context} must be a list.")
    for item in value:
        if not _is_non_bool_int(item):
            raise error_cls(f"{context} must contain only integer indices.")
    return tuple(value)


def _require_non_bool_int(value: object, context: str) -> None:
    if not _is_non_bool_int(value):
        raise AlignmentShardInvariantError(f"{context} must be an integer")


def _is_non_bool_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_non_bool_number(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )
