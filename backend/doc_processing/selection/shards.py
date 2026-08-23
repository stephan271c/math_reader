"""Compact durable Markdown-to-PDF mappings and canonical line hydration.

Alignment JSON deliberately stores only Markdown ranges and either a canonical
global PDF-line identity or exceptional inferred page geometry. Runtime read
models are hydrated from the canonical PDF-line artifact; alignment is not a
second copy of PDF text or layout.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any, NotRequired, TypedDict, cast
from uuid import UUID

from doc_processing.layout.artifacts.pdf_line_index import PdfLine, PdfLineIndex
from doc_processing.layout.layout_region_types import LineRegion, PdfRegion
from doc_processing.text_spans import SpanOverlapIndex

ALIGNMENT_VERSION = 10
ALIGNMENT_SHARD_VERSION = 6


class AlignmentShardInvariantError(ValueError):
    """A current compact alignment artifact violated its durable contract."""


class AlignmentMappingJson(TypedDict):
    markdown_start: int
    markdown_end: int
    global_pdf_line_index: int | None
    page_index: NotRequired[int]
    inferred_bbox: NotRequired[list[float]]


class AlignmentPageShardJson(TypedDict):
    version: int
    mappings: list[AlignmentMappingJson]


AlignmentLineJson = dict[str, Any]
AlignmentFragmentJson = dict[str, Any]


def _strict_non_negative_int(value: object, *, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise AlignmentShardInvariantError(
            f"{field} must be a strict non-negative integer"
        )
    return value


def _strict_bbox(value: object, *, field: str) -> tuple[float, float, float, float]:
    if not isinstance(value, list) or len(value) != 4:
        raise AlignmentShardInvariantError(f"{field} must contain four numbers")
    if not all(
        isinstance(item, int | float)
        and not isinstance(item, bool)
        and math.isfinite(float(item))
        for item in value
    ):
        raise AlignmentShardInvariantError(f"{field} must contain four finite numbers")
    bbox = tuple(float(item) for item in value)
    if bbox[0] > bbox[2] or bbox[1] > bbox[3]:
        raise AlignmentShardInvariantError(f"{field} has inverted coordinates")
    return cast(tuple[float, float, float, float], bbox)


@dataclass(frozen=True, slots=True)
class AlignmentFragmentReadModel:
    """A runtime Markdown range attached to a hydrated canonical line."""

    text: str | None
    markdown_start: int | None
    markdown_end: int | None
    sentence_indices: tuple[int, ...] = ()
    core_markdown_start: int | None = None
    core_markdown_end: int | None = None
    envelope_kind: str | None = None

    def __post_init__(self) -> None:
        if self.text is not None and not isinstance(self.text, str):
            raise AlignmentShardInvariantError("fragment text must be a string or null")
        if (self.markdown_start is None) != (self.markdown_end is None):
            raise AlignmentShardInvariantError("fragment offsets must both be set")
        if self.markdown_start is not None:
            start = _strict_non_negative_int(
                self.markdown_start, field="fragment markdown_start"
            )
            end = _strict_non_negative_int(
                self.markdown_end, field="fragment markdown_end"
            )
            if start >= end:
                raise AlignmentShardInvariantError(
                    "fragment requires markdown_start < markdown_end"
                )
        if not isinstance(self.sentence_indices, tuple) or not all(
            isinstance(item, int) and not isinstance(item, bool)
            for item in self.sentence_indices
        ):
            raise AlignmentShardInvariantError(
                "fragment sentence_indices must be integers"
            )


@dataclass(frozen=True, slots=True)
class AlignmentLineReadModel:
    """Canonical PDF line hydrated with compact alignment fragments."""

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
        for name in ("global_line_index", "page_index", "block_index", "line_index"):
            _strict_non_negative_int(getattr(self, name), field=f"line {name}")
        if not isinstance(self.bbox_2d, tuple) or len(self.bbox_2d) != 4:
            raise AlignmentShardInvariantError("line bbox_2d must be a four-tuple")
        if not all(
            isinstance(item, int | float)
            and not isinstance(item, bool)
            and math.isfinite(float(item))
            for item in self.bbox_2d
        ):
            raise AlignmentShardInvariantError(
                "line bbox_2d must contain finite numbers"
            )
        if not isinstance(self.text, str) or not isinstance(self.text_excerpt, str):
            raise AlignmentShardInvariantError("line text must be a string")
        if not isinstance(self.markdown_fragments, tuple):
            raise AlignmentShardInvariantError(
                "line markdown_fragments must be a tuple"
            )
        if not all(
            isinstance(item, AlignmentFragmentReadModel)
            for item in self.markdown_fragments
        ):
            raise AlignmentShardInvariantError(
                "line markdown_fragments must contain fragment read models"
            )
        if not isinstance(self.match_modes, tuple):
            raise AlignmentShardInvariantError("line match_modes must be a tuple")
        if not all(isinstance(item, str) for item in self.match_modes):
            raise AlignmentShardInvariantError("line match_modes must contain strings")


@dataclass(frozen=True, slots=True)
class AlignmentMappingReadModel:
    """One compact mapping, with geometry hydrated only for runtime use."""

    markdown_start: int
    markdown_end: int
    line: AlignmentLineReadModel | None
    page_index: int
    bbox_2d: tuple[float, float, float, float]

    @property
    def is_inferred(self) -> bool:
        return self.line is None


@dataclass(frozen=True, slots=True)
class _IndexedMapping:
    start: int
    end: int
    mapping: AlignmentMappingReadModel


def _line_region(mapping: AlignmentMappingReadModel) -> LineRegion:
    line = mapping.line
    if line is None:
        return {
            "page_index": mapping.page_index,
            "bbox_2d": list(mapping.bbox_2d),
            "match_mode": "inferred",
            "geometry_relation": "line_region",
        }
    return {
        "page_index": line.page_index,
        "block_index": line.block_index,
        "line_index": line.line_index,
        "global_line_index": line.global_line_index,
        "bbox_2d": list(line.bbox_2d),
        "text_excerpt": line.text_excerpt[:220],
        "geometry_relation": "line_region",
        "match_mode": "inferred" if "inferred" in line.match_modes else "direct",
    }


def _pdf_region(mapping: AlignmentMappingReadModel) -> PdfRegion:
    return {
        "page_index": mapping.page_index,
        "bbox_2d": list(mapping.bbox_2d),
        "coordinate_space": "pdf_page",
    }


@dataclass(frozen=True, slots=True)
class ResolvedSpanGeometry:
    pdf_regions: tuple[PdfRegion, ...]
    line_regions: tuple[LineRegion, ...]


@dataclass(frozen=True, slots=True)
class SelectionAlignmentIndex:
    """Complete-document in-memory span index over compact mappings."""

    lines: tuple[AlignmentLineReadModel, ...]
    mappings: tuple[AlignmentMappingReadModel, ...] = ()
    _mapping_span_index: SpanOverlapIndex[_IndexedMapping] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        mappings = self.mappings
        if not mappings:
            mappings = tuple(
                AlignmentMappingReadModel(
                    markdown_start=cast(int, fragment.markdown_start),
                    markdown_end=cast(int, fragment.markdown_end),
                    line=line,
                    page_index=line.page_index,
                    bbox_2d=line.bbox_2d,
                )
                for line in self.lines
                for fragment in line.markdown_fragments
                if fragment.markdown_start is not None
                and fragment.markdown_end is not None
            )
            object.__setattr__(self, "mappings", mappings)
        object.__setattr__(
            self,
            "_mapping_span_index",
            SpanOverlapIndex.build(
                [
                    _IndexedMapping(item.markdown_start, item.markdown_end, item)
                    for item in mappings
                ]
            ),
        )

    def mappings_for_markdown_span(
        self, start: object, end: object
    ) -> tuple[AlignmentMappingReadModel, ...]:
        found: dict[tuple[object, ...], AlignmentMappingReadModel] = {}
        for indexed in self._mapping_span_index.overlapping(start, end):
            item = indexed.mapping
            key = (
                item.page_index,
                item.line.global_line_index if item.line is not None else None,
                item.bbox_2d,
            )
            found[key] = item
        return tuple(
            sorted(
                found.values(),
                key=lambda item: (
                    item.page_index,
                    item.bbox_2d[1],
                    item.bbox_2d[0],
                    item.bbox_2d[3],
                    item.bbox_2d[2],
                    item.line.global_line_index if item.line is not None else math.inf,
                ),
            )
        )

    def lines_for_markdown_span(
        self, start: object, end: object
    ) -> tuple[AlignmentLineReadModel, ...]:
        return tuple(
            mapping.line
            for mapping in self.mappings_for_markdown_span(start, end)
            if mapping.line is not None
        )

    def line_regions_for_markdown_span(
        self, start: object, end: object
    ) -> tuple[LineRegion, ...]:
        return tuple(
            _line_region(item) for item in self.mappings_for_markdown_span(start, end)
        )

    def pdf_regions_for_markdown_span(
        self, start: object, end: object
    ) -> tuple[PdfRegion, ...]:
        return tuple(
            _pdf_region(item) for item in self.mappings_for_markdown_span(start, end)
        )

    def regions_for_markdown_span(
        self, start: object, end: object
    ) -> tuple[tuple[PdfRegion, ...], tuple[LineRegion, ...]]:
        mappings = self.mappings_for_markdown_span(start, end)
        return (
            tuple(_pdf_region(item) for item in mappings),
            tuple(_line_region(item) for item in mappings),
        )

    def resolve_markdown_spans(
        self, spans: Sequence[tuple[int, int]]
    ) -> tuple[ResolvedSpanGeometry, ...]:
        output: list[ResolvedSpanGeometry] = []
        for start, end in spans:
            pdf_regions, line_regions = self.regions_for_markdown_span(start, end)
            output.append(ResolvedSpanGeometry(pdf_regions, line_regions))
        return tuple(output)

    @classmethod
    def from_page_shards(
        cls, shards: Sequence[AlignmentPageShard]
    ) -> SelectionAlignmentIndex:
        return cls(
            lines=tuple(line for shard in shards for line in shard.lines),
            mappings=tuple(mapping for shard in shards for mapping in shard.mappings),
        )


@dataclass(frozen=True, slots=True)
class AlignmentPageSummary:
    """Build-time summary retained for diagnostics, never persisted in JSON."""

    page_index: int
    mapped_line_count: int
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    confidence: str | None

    def __post_init__(self) -> None:
        _strict_non_negative_int(self.page_index, field="alignment page_index")
        mapped_count = _strict_non_negative_int(
            self.mapped_line_count, field="alignment mapped_line_count"
        )
        values = (
            self.markdown_start_offset,
            self.markdown_end_offset,
            self.markdown_start_line,
            self.markdown_end_line,
        )
        if mapped_count == 0:
            if (
                any(value is not None for value in values)
                or self.confidence is not None
            ):
                raise AlignmentShardInvariantError(
                    "unmapped summary requires empty markdown bounds and confidence"
                )
            return
        if not all(value is not None for value in values):
            raise AlignmentShardInvariantError(
                "mapped summary requires complete markdown offsets and line bounds"
            )
        for name, value in zip(
            (
                "markdown_start_offset",
                "markdown_end_offset",
                "markdown_start_line",
                "markdown_end_line",
            ),
            values,
            strict=True,
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise AlignmentShardInvariantError(f"{name} must be an int")
        assert self.markdown_start_offset is not None
        assert self.markdown_end_offset is not None
        assert self.markdown_start_line is not None
        assert self.markdown_end_line is not None
        if self.markdown_start_offset >= self.markdown_end_offset:
            raise AlignmentShardInvariantError(
                "summary requires markdown_start_offset < markdown_end_offset"
            )
        if self.markdown_start_line < 1 or self.markdown_end_line < 1:
            raise AlignmentShardInvariantError(
                "summary requires positive markdown line bounds"
            )
        if self.markdown_start_line > self.markdown_end_line:
            raise AlignmentShardInvariantError(
                "summary requires markdown_start_line <= markdown_end_line"
            )
        if self.confidence not in {"high", "medium"}:
            raise AlignmentShardInvariantError("confidence must be high or medium")

    @property
    def is_mapped(self) -> bool:
        return self.markdown_start_offset is not None


def _mapping_from_json(
    value: object,
    *,
    page_index: int,
    lines_by_global_index: Mapping[int, PdfLine],
    markdown_text: str | None,
) -> AlignmentMappingReadModel:
    if not isinstance(value, dict):
        raise AlignmentShardInvariantError("alignment mapping must be a mapping")
    if set(value) not in (
        {"markdown_start", "markdown_end", "global_pdf_line_index"},
        {
            "markdown_start",
            "markdown_end",
            "global_pdf_line_index",
            "page_index",
            "inferred_bbox",
        },
    ):
        raise AlignmentShardInvariantError(
            "alignment mapping contains non-canonical fields"
        )
    start = _strict_non_negative_int(
        value.get("markdown_start"), field="markdown_start"
    )
    end = _strict_non_negative_int(value.get("markdown_end"), field="markdown_end")
    if start >= end:
        raise AlignmentShardInvariantError(
            "alignment mapping requires markdown_start < markdown_end"
        )
    if markdown_text is not None and end > len(markdown_text):
        raise AlignmentShardInvariantError("alignment mapping exceeds OCR Markdown")
    global_index = value.get("global_pdf_line_index")
    if global_index is None:
        inferred_page = _strict_non_negative_int(
            value.get("page_index"), field="page_index"
        )
        if inferred_page != page_index:
            raise AlignmentShardInvariantError(
                "inferred mapping page must match its row"
            )
        bbox = _strict_bbox(value.get("inferred_bbox"), field="inferred_bbox")
        return AlignmentMappingReadModel(start, end, None, inferred_page, bbox)
    global_index = _strict_non_negative_int(global_index, field="global_pdf_line_index")
    try:
        pdf_line = lines_by_global_index[global_index]
    except KeyError as exc:
        raise AlignmentShardInvariantError(
            f"alignment mapping references missing canonical PDF line {global_index}"
        ) from exc
    if pdf_line.page_index != page_index:
        raise AlignmentShardInvariantError("canonical PDF line belongs to another page")
    fragment = AlignmentFragmentReadModel(
        text=markdown_text[start:end] if markdown_text is not None else None,
        markdown_start=start,
        markdown_end=end,
    )
    line = _line_read_model(pdf_line, (fragment,))
    return AlignmentMappingReadModel(start, end, line, line.page_index, line.bbox_2d)


def _line_read_model(
    line: PdfLine,
    fragments: tuple[AlignmentFragmentReadModel, ...],
) -> AlignmentLineReadModel:
    return AlignmentLineReadModel(
        global_line_index=line.global_line_index,
        page_index=line.page_index,
        block_index=line.block_index,
        line_index=line.line_index,
        bbox_2d=line.bbox_2d.as_tuple,
        text=line.text,
        text_excerpt=line.text,
        markdown_fragments=fragments,
        match_modes=("direct",) if fragments else (),
    )


@dataclass(frozen=True, slots=True)
class AlignmentPageShard:
    page_index: int
    alignment_json: AlignmentPageShardJson
    pipeline_generation_id: UUID
    ocr_revision: int
    pdf_line_index: PdfLineIndex
    markdown_text: str | None = None
    lines: tuple[AlignmentLineReadModel, ...] = field(init=False, repr=False)
    mappings: tuple[AlignmentMappingReadModel, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _strict_non_negative_int(self.page_index, field="alignment page_index")
        if not isinstance(self.pipeline_generation_id, UUID):
            raise AlignmentShardInvariantError(
                "alignment pipeline generation is required"
            )
        _strict_non_negative_int(self.ocr_revision, field="alignment ocr_revision")
        if not isinstance(self.pdf_line_index, PdfLineIndex):
            raise AlignmentShardInvariantError("canonical PDF line index is required")
        payload = self.alignment_json
        if not isinstance(payload, dict) or set(payload) != {"version", "mappings"}:
            raise AlignmentShardInvariantError(
                "alignment JSON must contain only version and mappings"
            )
        if payload.get("version") != ALIGNMENT_SHARD_VERSION:
            raise AlignmentShardInvariantError(
                f"alignment JSON version must be {ALIGNMENT_SHARD_VERSION}"
            )
        raw_mappings = payload.get("mappings")
        if not isinstance(raw_mappings, list):
            raise AlignmentShardInvariantError("alignment JSON mappings must be a list")
        canonical_page_lines = tuple(
            line
            for line in self.pdf_line_index.lines
            if line.page_index == self.page_index
        )
        lines_by_index = {line.global_line_index: line for line in canonical_page_lines}
        mappings = tuple(
            _mapping_from_json(
                item,
                page_index=self.page_index,
                lines_by_global_index=lines_by_index,
                markdown_text=self.markdown_text,
            )
            for item in raw_mappings
        )
        fragments_by_line: dict[int, list[AlignmentFragmentReadModel]] = {}
        for mapping in mappings:
            if mapping.line is None:
                continue
            fragments_by_line.setdefault(mapping.line.global_line_index, []).append(
                mapping.line.markdown_fragments[0]
            )
        hydrated_lines = tuple(
            _line_read_model(
                line,
                tuple(fragments_by_line.get(line.global_line_index, ())),
            )
            for line in canonical_page_lines
        )
        hydrated_by_index = {line.global_line_index: line for line in hydrated_lines}
        hydrated_mappings = tuple(
            AlignmentMappingReadModel(
                item.markdown_start,
                item.markdown_end,
                hydrated_by_index[item.line.global_line_index]
                if item.line is not None
                else None,
                item.page_index,
                item.bbox_2d,
            )
            for item in mappings
        )
        object.__setattr__(self, "lines", hydrated_lines)
        object.__setattr__(self, "mappings", hydrated_mappings)

    @property
    def alignment_version(self) -> int:
        return ALIGNMENT_VERSION

    @classmethod
    def from_stored_fields(
        cls,
        *,
        page_index: int,
        alignment_version: int,
        pipeline_generation_id: UUID | None,
        ocr_revision: int,
        alignment_json: dict[str, Any],
        pdf_line_index: PdfLineIndex,
        markdown_text: str | None = None,
    ) -> AlignmentPageShard:
        if alignment_version != ALIGNMENT_VERSION:
            raise AlignmentShardInvariantError("alignment row version is stale")
        if not isinstance(pipeline_generation_id, UUID):
            raise AlignmentShardInvariantError("alignment row generation is missing")
        return cls(
            page_index=page_index,
            alignment_json=cast(AlignmentPageShardJson, alignment_json),
            pipeline_generation_id=pipeline_generation_id,
            ocr_revision=ocr_revision,
            pdf_line_index=pdf_line_index,
            markdown_text=markdown_text,
        )


def parse_alignment_line_read_models(
    value: object,
    *,
    markdown_text: str | None,
    error_cls: type[ValueError] = AlignmentShardInvariantError,
    context: str = "alignment.lines",
) -> tuple[AlignmentLineReadModel, ...]:
    """Parse the transient expanded-line shape accepted by low-level resolvers."""

    if not isinstance(value, list):
        raise error_cls(f"{context} must be a list")
    output: list[AlignmentLineReadModel] = []
    for offset, item in enumerate(value):
        line_path = f"{context}[{offset}]"
        if not isinstance(item, dict):
            raise error_cls(f"{line_path} must be a mapping")
        text = item.get("text")
        if not isinstance(text, str):
            raise error_cls(f"{line_path}.text must be a string")
        raw_fragments = item.get("markdown_fragments", [])
        if not isinstance(raw_fragments, list):
            raise error_cls(f"{line_path}.markdown_fragments must be a list")
        fragments: list[AlignmentFragmentReadModel] = []
        for fragment_offset, raw_fragment in enumerate(raw_fragments):
            fragment_path = f"{line_path}.markdown_fragments[{fragment_offset}]"
            if not isinstance(raw_fragment, dict):
                raise error_cls(f"{fragment_path} must be a mapping")
            fragment_text = raw_fragment.get("text")
            if fragment_text is not None and not isinstance(fragment_text, str):
                raise error_cls(f"{fragment_path}.text must be a string or null")
            start: int | None = None
            end: int | None = None
            if "markdown_offsets" in raw_fragment:
                offsets_value = raw_fragment["markdown_offsets"]
                if not isinstance(offsets_value, dict):
                    raise error_cls(
                        f"{fragment_path}.markdown_offsets must be a mapping"
                    )
                raw_start = offsets_value.get("start")
                raw_end = offsets_value.get("end")
                if (
                    not isinstance(raw_start, int)
                    or isinstance(raw_start, bool)
                    or not isinstance(raw_end, int)
                    or isinstance(raw_end, bool)
                    or raw_start < 0
                    or raw_start >= raw_end
                ):
                    raise error_cls(
                        f"{fragment_path}.markdown_offsets requires 0 <= start < end"
                    )
                if markdown_text is not None and raw_end > len(markdown_text):
                    raise error_cls(
                        f"{fragment_path}.markdown_offsets exceeds markdown length"
                    )
                start, end = raw_start, raw_end
                fragment_text = (
                    markdown_text[start:end]
                    if markdown_text is not None
                    else fragment_text
                )
            sentence_indices = raw_fragment.get("sentence_indices", [])
            if not isinstance(sentence_indices, list) or not all(
                isinstance(item, int) and not isinstance(item, bool)
                for item in sentence_indices
            ):
                raise error_cls(f"{fragment_path}.sentence_indices must be integers")
            core_start: int | None = None
            core_end: int | None = None
            envelope_kind: str | None = None
            if (raw_context := raw_fragment.get("context")) is not None:
                if not isinstance(raw_context, dict) or start is None or end is None:
                    raise error_cls(f"{fragment_path}.context requires mapped offsets")
                core = raw_context.get("core_markdown_offsets")
                if not isinstance(core, dict):
                    raise error_cls(
                        f"{fragment_path}.context.core_markdown_offsets "
                        "must be a mapping"
                    )
                core_start = core.get("start")
                core_end = core.get("end")
                if (
                    not isinstance(core_start, int)
                    or isinstance(core_start, bool)
                    or not isinstance(core_end, int)
                    or isinstance(core_end, bool)
                    or not start <= core_start < core_end <= end
                ):
                    raise error_cls(
                        f"{fragment_path}.context core must be contained by offsets"
                    )
                raw_kind = raw_context.get("envelope_kind")
                if not isinstance(raw_kind, str):
                    raise error_cls(
                        f"{fragment_path}.context.envelope_kind must be a string"
                    )
                envelope_kind = raw_kind
            try:
                fragments.append(
                    AlignmentFragmentReadModel(
                        text=fragment_text,
                        markdown_start=start,
                        markdown_end=end,
                        sentence_indices=tuple(sentence_indices),
                        core_markdown_start=core_start,
                        core_markdown_end=core_end,
                        envelope_kind=envelope_kind,
                    )
                )
            except (AlignmentShardInvariantError, TypeError, ValueError) as exc:
                raise error_cls(f"{fragment_path}: {exc}") from exc
        try:
            bbox = _strict_bbox(item.get("bbox_2d"), field=f"{line_path}.bbox_2d")
            match_modes = item.get("match_modes", [])
            if not isinstance(match_modes, list) or not all(
                isinstance(mode, str) for mode in match_modes
            ):
                raise AlignmentShardInvariantError(
                    f"{line_path}.match_modes must be a list of strings"
                )
            output.append(
                AlignmentLineReadModel(
                    global_line_index=_strict_non_negative_int(
                        item.get("global_line_index"),
                        field=f"{line_path}.global_line_index",
                    ),
                    page_index=_strict_non_negative_int(
                        item.get("page_index"), field=f"{line_path}.page_index"
                    ),
                    block_index=_strict_non_negative_int(
                        item.get("block_index"), field=f"{line_path}.block_index"
                    ),
                    line_index=_strict_non_negative_int(
                        item.get("line_index"), field=f"{line_path}.line_index"
                    ),
                    bbox_2d=bbox,
                    text=text,
                    text_excerpt=text,
                    markdown_fragments=tuple(fragments),
                    match_modes=tuple(match_modes),
                )
            )
        except (AlignmentShardInvariantError, TypeError, ValueError) as exc:
            raise error_cls(str(exc)) from exc
    return tuple(output)


__all__ = [
    "ALIGNMENT_SHARD_VERSION",
    "ALIGNMENT_VERSION",
    "AlignmentFragmentJson",
    "AlignmentFragmentReadModel",
    "AlignmentLineJson",
    "AlignmentLineReadModel",
    "AlignmentMappingJson",
    "AlignmentMappingReadModel",
    "AlignmentPageShard",
    "AlignmentPageShardJson",
    "AlignmentPageSummary",
    "AlignmentShardInvariantError",
    "ResolvedSpanGeometry",
    "SelectionAlignmentIndex",
    "parse_alignment_line_read_models",
]
