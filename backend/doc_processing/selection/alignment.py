"""Alignment page-shard builder.

Builds per-page JSON shards that map rendered PDF line geometry to OCR markdown
fragments. Runtime caches are stored as ``DocumentAlignmentPage`` rows and used
by the selection resolution endpoint to convert raw EmbedPDF selection rects to
OCR markdown where alignment exists, while preserving raw PDF line text for
unmapped lines.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TypeGuard, TypedDict
from uuid import UUID

from doc_processing.layout.artifacts.bbox_index import (
    build_selection_page_geometry_bbox_index,
)
from doc_processing.layout.artifacts.ocr_blocks import (
    OcrBlocksView,
    retained_ocr_block_starts_by_page,
)
from doc_processing.layout.alignment.fragment_span_builder import (
    build_pdf_backed_page_fragment_spans,
)
from doc_processing.layout.layout_region_types import (
    CandidateLine,
    ContextEnvelopeKind,
    DocumentFragmentSpan,
    LineRegion,
    LineRegionSourceMode,
    PdfRegion,
    PdfBlockRegion,
    LineSpanCandidate,
)
from doc_processing.layout.resolution.line_region_contracts import (
    LineRegionContractError,
    ResolvedLineRegion,
    line_sort_key,
    resolve_line_region,
)
from doc_processing.layout.alignment.line_match_modes import (
    line_match_kind_from_region_source_mode,
)
from doc_processing.layout.alignment.line_candidate_selection import (
    select_monotonic_line_candidates,
)
from doc_processing.layout.alignment.line_span_candidates import (
    line_span_candidates_for_lines,
)
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLine,
    PdfLineIndex,
    PdfPageMeta,
    normalize_geometry_match_text,
)
from doc_processing.matching.tokens import (
    TokenWindow,
    TokenizedText,
)
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot
from doc_processing.selection.compact_page_ownership import (
    CompactAlignmentRebuildError,
    bounded_page_geometry_bbox,
    partition_markdown_across_ocr_pages,
)
from doc_processing.selection.shards import (
    ALIGNMENT_SHARD_VERSION,
    ALIGNMENT_VERSION as ALIGNMENT_VERSION,
    AlignmentFragmentJson,
    AlignmentLineJson,
    AlignmentMappingJson,
    AlignmentPageSummary,
    AlignmentPageShard,
    AlignmentPageShardJson,
)
from doc_processing.text_spans import TextSlice, TextSpan, trim_text_span

logger = logging.getLogger(__name__)


class AlignmentBuildInvariantError(ValueError):
    """Alignment build parts violated the serializer contract."""


class AlignmentSourceUnsupportedError(ValueError):
    """Canonical OCR/PDF geometry cannot produce useful selection alignment."""


class _BuiltAlignmentLineJson(TypedDict):
    page_index: int
    bbox_2d: list[float]
    global_line_index: int
    block_index: int
    line_index: int
    text: str
    markdown_fragments: list[AlignmentFragmentJson]
    match_modes: list[str]


@dataclass(frozen=True, slots=True)
class _LineMarkdownSlice:
    line: PdfLine
    slice: TextSlice
    match_mode: object
    sort_key: tuple[int, int, int, int]
    provenance_stages: tuple[str, ...]
    core_start: int
    core_end: int
    envelope_kind: ContextEnvelopeKind


@dataclass(frozen=True, slots=True)
class _MarkdownLineNumberIndex:
    """One-pass newline index for repeated one-based line-number lookups."""

    text_length: int
    newline_offsets: tuple[int, ...]
    newline_run_starts: tuple[int, ...]
    newline_run_ends: tuple[int, ...]

    @classmethod
    def build(cls, markdown_text: str) -> _MarkdownLineNumberIndex:
        newline_offsets: list[int] = []
        newline_run_starts: list[int] = []
        newline_run_ends: list[int] = []
        in_newline_run = False
        for offset, character in enumerate(markdown_text):
            if character != "\n":
                in_newline_run = False
                continue
            newline_offsets.append(offset)
            if not in_newline_run:
                newline_run_starts.append(offset)
                newline_run_ends.append(offset + 1)
                in_newline_run = True
            else:
                newline_run_ends[-1] = offset + 1
        return cls(
            text_length=len(markdown_text),
            newline_offsets=tuple(newline_offsets),
            newline_run_starts=tuple(newline_run_starts),
            newline_run_ends=tuple(newline_run_ends),
        )


def _markdown_line_number_for_char_offset(
    line_number_index: _MarkdownLineNumberIndex,
    offset: int,
    *,
    is_end_offset: bool = False,
) -> int:
    if line_number_index.text_length == 0:
        return 1

    clamped = max(0, min(offset, line_number_index.text_length))
    if is_end_offset and clamped > 0:
        clamped -= 1
        run_index = bisect_right(line_number_index.newline_run_starts, clamped) - 1
        if run_index >= 0 and clamped < line_number_index.newline_run_ends[run_index]:
            clamped = max(0, line_number_index.newline_run_starts[run_index] - 1)
    return bisect_left(line_number_index.newline_offsets, clamped) + 1


# ---------------------------------------------------------------------------
# Markdown and line-region helpers
# ---------------------------------------------------------------------------


def _trimmed_markdown_slice(
    markdown_text: str, start: int, end: int
) -> TextSlice | None:
    trimmed = trim_text_span(markdown_text, start, end)
    if trimmed is None:
        return None
    span, text = trimmed
    return TextSlice(span=span, text=text)


def _is_non_bool_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _line_markdown_slice_from_candidate(
    candidate_line: CandidateLine,
    *,
    markdown_slice: TextSlice,
    mode: LineRegionSourceMode,
    provenance_stages: tuple[str, ...] = (),
    final_multiline_split: bool = False,
) -> _LineMarkdownSlice:
    final_stage = ("final_multiline_split",) if final_multiline_split else ()
    stages = _ordered_unique_stages(
        (
            *provenance_stages,
            _provenance_stage_from_candidate_mode(mode),
            *final_stage,
        )
    )
    return _LineMarkdownSlice(
        line=candidate_line.line,
        slice=markdown_slice,
        match_mode=line_match_kind_from_region_source_mode(mode).match_mode,
        sort_key=line_sort_key(candidate_line.line),
        provenance_stages=stages,
        core_start=markdown_slice.start,
        core_end=markdown_slice.end,
        envelope_kind="core",
    )


def _ordered_unique_stages(stages: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(stage for stage in stages if stage))


def _provenance_stage_from_candidate_mode(mode: LineRegionSourceMode) -> str:
    if mode in {"full", "compact_full", "prefix", "suffix"}:
        return "direct_or_compact_evidence"
    if mode in {"fuzzy_full", "fuzzy_prefix", "fuzzy_suffix"}:
        return "fuzzy_or_approximate_evidence"
    if mode == "gapped_edge":
        return "gapped_edge_recovery"
    if mode == "interpolated":
        return "anchored_interpolation"
    raise ValueError(f"Unknown line-region source mode: {mode!r}")


def _provenance_stages_from_region(region: ResolvedLineRegion) -> tuple[str, ...]:
    if region.inference_reason == "anchor_interpolation":
        return (
            "unanchored_interpolation"
            if region.interpolation_anchor_status == "unanchored"
            else "anchored_interpolation",
        )
    if region.inference_reason == "gapped_edge":
        return ("gapped_edge_recovery",)
    if region.inference_reason == "fuzzy_anchor":
        return ("fuzzy_or_approximate_evidence",)
    if region.inference_reason == "anchor_closure":
        return ("anchored_interpolation",)
    if region.match_mode == "direct" or region.inference_reason == "edge_match":
        return ("direct_or_compact_evidence",)
    if region.match_mode == "inferred":
        return ("fuzzy_or_approximate_evidence",)
    return ()


def _ordered_unique_line_regions(
    line_regions: Sequence[ResolvedLineRegion],
) -> list[ResolvedLineRegion]:
    ordered_regions: list[ResolvedLineRegion] = []
    seen: set[int] = set()

    for region in sorted(line_regions, key=lambda item: item.sort_key):
        global_line_index = region.line.global_line_index
        if global_line_index in seen:
            continue
        seen.add(global_line_index)
        ordered_regions.append(region)

    return ordered_regions


def _markdown_slice_for_relative_span(
    *,
    fragment: TextSlice,
    relative_start: int,
    relative_end: int,
) -> TextSlice | None:
    trimmed = trim_text_span(fragment.text, relative_start, relative_end)
    if trimmed is None:
        return None
    span, text = trimmed
    return TextSlice(
        span=TextSpan(
            start=fragment.start + span.start,
            end=fragment.start + span.end,
        ),
        text=text,
    )


# ---------------------------------------------------------------------------
# Fragment-to-line-record attachment
# ---------------------------------------------------------------------------


def _interpolate_bounded_line_slices(
    *,
    fragment: TextSlice,
    token_window: TokenWindow,
    candidate_lines: list[CandidateLine],
    selected: list[LineSpanCandidate | None],
    source_regions: Sequence[ResolvedLineRegion],
) -> list[_LineMarkdownSlice]:
    """Fill only unresolved line slices bounded by mapped neighbors.

    Unbounded runs deliberately remain unmapped so runtime resolution can fall
    back to raw PDF text for those edges.
    """
    slices: list[_LineMarkdownSlice] = []
    run_start = 0
    while run_start < len(selected):
        if selected[run_start] is not None:
            run_start += 1
            continue

        run_end = run_start
        while run_end < len(selected) and selected[run_end] is None:
            run_end += 1

        previous = selected[run_start - 1] if run_start > 0 else None
        following = selected[run_end] if run_end < len(selected) else None
        if (
            previous is None
            or following is None
            or previous.token_end >= following.token_start
        ):
            run_start = run_end
            continue

        left_boundary = previous.token_end
        right_boundary = following.token_start
        available_tokens = right_boundary - left_boundary
        unresolved_indices = list(range(run_start, run_end))
        if available_tokens < len(unresolved_indices):
            run_start = run_end
            continue

        weights = [
            max(1, len(candidate_lines[index].line_tokens))
            for index in unresolved_indices
        ]
        total_weight = max(1, sum(weights))
        consumed_weight = 0
        token_cursor = left_boundary

        for index, weight in zip(unresolved_indices, weights, strict=True):
            token_start = token_cursor
            consumed_weight += weight
            token_end = left_boundary + round(
                available_tokens * consumed_weight / total_weight
            )
            token_end = max(token_start + 1, min(right_boundary, token_end))
            if index == unresolved_indices[-1]:
                token_end = right_boundary

            raw_span = token_window.raw_span_for_absolute_strict(token_start, token_end)
            if raw_span is None:
                token_cursor = token_end
                continue

            relative_start, relative_end = raw_span
            if index == unresolved_indices[0]:
                relative_start = previous.raw_end
            if index == unresolved_indices[-1]:
                relative_end = following.raw_start
            markdown_slice = _markdown_slice_for_relative_span(
                fragment=fragment,
                relative_start=relative_start,
                relative_end=relative_end,
            )
            if markdown_slice is not None:
                slices.append(
                    _line_markdown_slice_from_candidate(
                        candidate_lines[index],
                        markdown_slice=markdown_slice,
                        mode="interpolated",
                        provenance_stages=_provenance_stages_from_region(
                            source_regions[index]
                        ),
                        final_multiline_split=True,
                    )
                )
            token_cursor = token_end

        run_start = run_end

    return slices


def _split_multiline_fragment_by_pdf_lines(
    *,
    fragment: TextSlice,
    line_regions: Sequence[ResolvedLineRegion],
) -> list[_LineMarkdownSlice]:
    """Split a multiline markdown fragment using raw PDF line text as anchors."""
    if len(line_regions) <= 1:
        if not line_regions:
            return []
        return [
            _LineMarkdownSlice(
                line=line_regions[0].line,
                slice=fragment,
                match_mode=line_regions[0].match_mode,
                sort_key=line_regions[0].sort_key,
                provenance_stages=_provenance_stages_from_region(line_regions[0]),
                core_start=fragment.start,
                core_end=fragment.end,
                envelope_kind="core",
            )
        ]

    ordered_regions = _ordered_unique_line_regions(line_regions)
    if not ordered_regions:
        return []

    tokenized_fragment = TokenizedText.from_text(
        fragment.text, normalize_geometry_match_text
    )
    token_window = tokenized_fragment.full_window
    if not token_window.has_tokens:
        return []

    candidate_lines: list[CandidateLine] = []
    for index, region in enumerate(ordered_regions):
        candidate_lines.append(
            CandidateLine(
                line=region.effective_line,
                group_index=0,
                line_index_in_group=index,
                spatial_score=1.0,
                geometry_relation=region.geometry_relation,
            )
        )
    candidates_by_line = line_span_candidates_for_lines(
        candidate_lines,
        line_offsets=range(len(candidate_lines)),
        token_window=token_window,
        include_gapped_edge=True,
    )
    candidates_by_line = [
        [
            candidate
            for candidate in candidates
            if not candidate.mode.startswith("fuzzy_")
            or candidate.token_end - candidate.token_start
            >= max(2, len(candidate_line.line_tokens) - 1)
        ]
        for candidate_line, candidates in zip(
            candidate_lines, candidates_by_line, strict=True
        )
    ]
    monotonic_mapping = select_monotonic_line_candidates(candidates_by_line)
    slices: list[_LineMarkdownSlice] = []

    for candidate_line, candidate in zip(
        candidate_lines, monotonic_mapping, strict=True
    ):
        if candidate is None:
            continue
        raw_span = token_window.raw_span_for_absolute_strict(
            candidate.token_start,
            candidate.token_end,
        )
        if raw_span is None:
            continue

        relative_start, relative_end = raw_span
        markdown_slice = _markdown_slice_for_relative_span(
            fragment=fragment,
            relative_start=relative_start,
            relative_end=relative_end,
        )
        if markdown_slice is None:
            continue
        slices.append(
            _line_markdown_slice_from_candidate(
                candidate_line,
                markdown_slice=markdown_slice,
                mode=candidate.mode,
                provenance_stages=_provenance_stages_from_region(
                    ordered_regions[candidate_line.line_index_in_group]
                ),
                final_multiline_split=True,
            )
        )

    slices.extend(
        _interpolate_bounded_line_slices(
            fragment=fragment,
            token_window=token_window,
            candidate_lines=candidate_lines,
            selected=monotonic_mapping,
            source_regions=ordered_regions,
        )
    )
    slices.sort(
        key=lambda item: (
            item.slice.start,
            item.slice.end,
            item.sort_key,
        )
    )

    return slices


def _line_record_from_pdf_line(line: PdfLine) -> _BuiltAlignmentLineJson:
    return {
        "global_line_index": line.global_line_index,
        "page_index": line.page_index,
        "block_index": line.block_index,
        "line_index": line.line_index,
        "bbox_2d": line.bbox_2d.to_list(),
        "text": line.text,
        "markdown_fragments": [],
        "match_modes": [],
    }


def _line_slices_from_authoritative_evidence(
    *,
    markdown_text: str,
    fragment: DocumentFragmentSpan,
    line_regions: Sequence[ResolvedLineRegion],
    page_index: int,
) -> list[_LineMarkdownSlice]:
    assignment_indices = [
        assignment.global_line_index for assignment in fragment.line_assignments
    ]
    if len(set(assignment_indices)) != len(assignment_indices):
        raise AlignmentBuildInvariantError(
            "Authoritative line assignments contain duplicate line identities."
        )

    region_indices = [region.line.global_line_index for region in line_regions]
    if len(set(region_indices)) != len(region_indices):
        raise AlignmentBuildInvariantError(
            "Authoritative line regions contain duplicate line identities."
        )
    if any(region.line.page_index != page_index for region in line_regions):
        raise AlignmentBuildInvariantError(
            "Authoritative line assignment references a line from another page."
        )

    assignment_index_set = set(assignment_indices)
    region_index_set = set(region_indices)
    if assignment_index_set != region_index_set:
        missing = sorted(region_index_set - assignment_index_set)
        unknown = sorted(assignment_index_set - region_index_set)
        raise AlignmentBuildInvariantError(
            "Authoritative line assignment identities must exactly match resolved "
            f"line regions; missing assignments={missing}, unknown assignments={unknown}."
        )

    assignments_by_line_index = {
        assignment.global_line_index: assignment
        for assignment in fragment.line_assignments
    }
    slices: list[_LineMarkdownSlice] = []
    for region in sorted(line_regions, key=lambda item: item.sort_key):
        assignment = assignments_by_line_index[region.line.global_line_index]
        if (
            assignment.start < fragment.start
            or assignment.end > fragment.end
            or assignment.start < 0
            or assignment.end > len(markdown_text)
        ):
            raise AlignmentBuildInvariantError(
                "Authoritative line assignment Markdown span is out of range."
            )
        if not (
            assignment.start
            <= assignment.core_start
            < assignment.core_end
            <= assignment.end
        ):
            raise AlignmentBuildInvariantError(
                "Authoritative line assignment core is outside its Markdown span."
            )
        markdown_slice = _trimmed_markdown_slice(
            markdown_text, assignment.start, assignment.end
        )
        if markdown_slice is None:
            raise AlignmentBuildInvariantError(
                "Authoritative line assignment became empty after trimming."
            )
        core_start = max(markdown_slice.start, assignment.core_start)
        core_end = min(markdown_slice.end, assignment.core_end)
        if core_start >= core_end:
            raise AlignmentBuildInvariantError(
                "Authoritative line assignment core became empty after trimming."
            )
        slices.append(
            _LineMarkdownSlice(
                line=region.line,
                slice=markdown_slice,
                match_mode=region.match_mode,
                sort_key=region.sort_key,
                provenance_stages=_provenance_stages_from_region(region),
                core_start=core_start,
                core_end=core_end,
                envelope_kind=assignment.envelope_kind,
            )
        )
    return slices


def _attach_fragment_spans_to_pdf_line_records(
    *,
    markdown_text: str,
    fragment_spans: list[DocumentFragmentSpan],
    line_records_by_index: dict[int, _BuiltAlignmentLineJson],
    pdf_lines_by_index: dict[int, PdfLine],
    page_index: int,
) -> None:
    """Attach markdown offsets to page line records without changing shard shape."""
    fragments_by_line_and_key: dict[
        int, dict[tuple[int, int, str], AlignmentFragmentJson]
    ] = {line_index: {} for line_index in line_records_by_index}

    for frag in fragment_spans:
        line_regions: list[ResolvedLineRegion] = []
        for region_offset, line_region in enumerate(frag.line_regions):
            if not isinstance(line_region, dict):
                raise AlignmentBuildInvariantError(
                    "PDF-backed alignment shard for page "
                    f"{page_index} fragment {frag.start}:{frag.end} line region "
                    f"{region_offset} must be a mapping, got "
                    f"{type(line_region).__name__}."
                )
            try:
                line_regions.append(
                    resolve_line_region(
                        line_region,
                        page_index=page_index,
                        pdf_lines_by_index=pdf_lines_by_index,
                    )
                )
            except LineRegionContractError as exc:
                raise AlignmentBuildInvariantError(str(exc)) from exc
        if frag.evidence_kind == "authoritative_line_slices":
            split_fragments = _line_slices_from_authoritative_evidence(
                markdown_text=markdown_text,
                fragment=frag,
                line_regions=line_regions,
                page_index=page_index,
            )
            fragment = None
        else:
            fragment = _trimmed_markdown_slice(markdown_text, frag.start, frag.end)
            if fragment is None:
                continue

        if frag.evidence_kind == "hybrid_core_envelope":
            assert fragment is not None
            assert frag.occurrence_core is not None
            core_start = max(fragment.start, frag.occurrence_core.start)
            core_end = min(fragment.end, frag.occurrence_core.end)
            if core_start >= core_end:
                raise AlignmentBuildInvariantError(
                    "Hybrid occurrence core was removed while trimming its envelope."
                )
            split_fragments = [
                _LineMarkdownSlice(
                    line=region.line,
                    slice=fragment,
                    match_mode=region.match_mode,
                    sort_key=region.sort_key,
                    provenance_stages=_provenance_stages_from_region(region),
                    core_start=core_start,
                    core_end=core_end,
                    envelope_kind=frag.envelope_kind,
                )
                for region in _ordered_unique_line_regions(line_regions)
            ]
        elif frag.evidence_kind == "coarse":
            assert fragment is not None
            split_fragments = _split_multiline_fragment_by_pdf_lines(
                fragment=fragment,
                line_regions=line_regions,
            )
        for line_fragment in split_fragments:
            global_line_index = line_fragment.line.global_line_index
            line_record = line_records_by_index[global_line_index]
            markdown_slice = line_fragment.slice

            match_mode = line_fragment.match_mode
            dedupe_key = (
                markdown_slice.start,
                markdown_slice.end,
                str(match_mode or ""),
            )
            fragments_by_key = fragments_by_line_and_key.setdefault(
                global_line_index, {}
            )
            if existing_fragment := fragments_by_key.get(dedupe_key):
                existing_provenance = existing_fragment.get("provenance")
                assert existing_provenance is not None
                merged_stages = _ordered_unique_stages(
                    (
                        *existing_provenance["stages"],
                        *line_fragment.provenance_stages,
                    )
                )
                existing_provenance["stages"] = list(merged_stages)
                existing_provenance["unanchored_interpolation"] = (
                    "unanchored_interpolation" in merged_stages
                )
                continue

            if (
                isinstance(match_mode, str)
                and match_mode not in line_record["match_modes"]
            ):
                line_record["match_modes"].append(match_mode)

            fragment_json: AlignmentFragmentJson = {
                "markdown_offsets": {
                    "start": markdown_slice.start,
                    "end": markdown_slice.end,
                },
                "provenance": {
                    "stages": list(line_fragment.provenance_stages),
                    "unanchored_interpolation": (
                        "unanchored_interpolation" in line_fragment.provenance_stages
                    ),
                },
                "context": {
                    "core_markdown_offsets": {
                        "start": line_fragment.core_start,
                        "end": line_fragment.core_end,
                    },
                    "envelope_kind": line_fragment.envelope_kind,
                },
            }
            line_record["markdown_fragments"].append(fragment_json)
            fragments_by_key[dedupe_key] = fragment_json


def _finalize_line_records(
    line_records_by_index: dict[int, _BuiltAlignmentLineJson],
) -> list[AlignmentLineJson]:
    lines: list[AlignmentLineJson] = []
    for line_index in sorted(line_records_by_index):
        record = line_records_by_index[line_index]
        record["markdown_fragments"].sort(
            key=lambda item: (
                item.get("markdown_offsets", {}).get("start", 0),
                item.get("markdown_offsets", {}).get("end", 0),
            )
        )
        record["match_modes"] = sorted(record["match_modes"])
        finalized_record: AlignmentLineJson = {
            "global_line_index": record["global_line_index"],
            "page_index": record["page_index"],
            "block_index": record["block_index"],
            "line_index": record["line_index"],
            "bbox_2d": record["bbox_2d"],
            "text": record["text"],
            "markdown_fragments": record["markdown_fragments"],
            "match_modes": record["match_modes"],
        }
        lines.append(finalized_record)
    return lines


def _uncovered_fragment_ranges(
    *,
    markdown_text: str,
    fragment: DocumentFragmentSpan,
    covered: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return non-blank portions of one admitted fragment lacking a line map."""

    cursor = fragment.start
    output: list[tuple[int, int]] = []
    for start, end in sorted(covered):
        start = max(fragment.start, start)
        end = min(fragment.end, end)
        if start > cursor:
            trimmed = trim_text_span(markdown_text, cursor, start)
            if trimmed is not None:
                output.append((trimmed[0].start, trimmed[0].end))
        cursor = max(cursor, end)
    if cursor < fragment.end:
        trimmed = trim_text_span(markdown_text, cursor, fragment.end)
        if trimmed is not None:
            output.append((trimmed[0].start, trimmed[0].end))
    return output


def _inferred_bbox_for_fragment(
    *,
    fragment: DocumentFragmentSpan | None,
    markdown_start: int,
    markdown_end: int,
    page_index: int,
    pdf_lines_by_index: dict[int, PdfLine],
    mapped_geometry: Sequence[tuple[int, int, list[float]]],
) -> list[float]:
    """Choose bounded construction-time geometry for an OCR-only fragment."""

    block = fragment.pdf_block_region if fragment is not None else None
    if block is not None and block.get("page_index") == page_index:
        bbox = block.get("bbox_2d")
        if isinstance(bbox, list) and len(bbox) == 4:
            return [float(value) for value in bbox]

    preceding = [item for item in mapped_geometry if item[1] <= markdown_start]
    following = [item for item in mapped_geometry if item[0] >= markdown_end]
    previous = max(preceding, key=lambda item: item[1], default=None)
    next_item = min(following, key=lambda item: item[0], default=None)
    if previous is not None and next_item is not None:
        previous_bbox = previous[2]
        next_bbox = next_item[2]
        if previous_bbox[3] <= next_bbox[1]:
            return [
                min(previous_bbox[0], next_bbox[0]),
                previous_bbox[3],
                max(previous_bbox[2], next_bbox[2]),
                next_bbox[1],
            ]
        previous_distance = markdown_start - previous[1]
        next_distance = next_item[0] - markdown_end
        return list(previous_bbox if previous_distance <= next_distance else next_bbox)
    if previous is not None:
        return list(previous[2])
    if next_item is not None:
        return list(next_item[2])

    referenced = [
        pdf_lines_by_index[global_index]
        for region in (fragment.line_regions if fragment is not None else ())
        if isinstance(region, dict)
        and isinstance((global_index := region.get("global_line_index")), int)
        and not isinstance(global_index, bool)
        and global_index in pdf_lines_by_index
    ]
    if referenced:
        return [
            min(line.bbox_2d.x0 for line in referenced),
            min(line.bbox_2d.y0 for line in referenced),
            max(line.bbox_2d.x1 for line in referenced),
            max(line.bbox_2d.y1 for line in referenced),
        ]

    page_lines = sorted(pdf_lines_by_index.values(), key=lambda line: line.bbox_2d.y0)
    if page_lines:
        # Boundary fragments use the nearest admitted line. The mapping remains
        # exceptional because it has no truthful line identity of its own.
        return page_lines[0].bbox_2d.to_list()
    raise AlignmentBuildInvariantError(
        "Admitted Markdown fragment has no PDF line, OCR block, or neighboring "
        f"page geometry for page {page_index}; reprocessing is required."
    )


def _compact_mappings_from_lines(
    *,
    markdown_text: str,
    page_index: int,
    lines: list[AlignmentLineJson],
    fragment_spans: Sequence[DocumentFragmentSpan],
    pdf_lines_by_index: dict[int, PdfLine],
    page_markdown_start: int | None = None,
    page_markdown_end: int | None = None,
) -> list[AlignmentMappingJson]:
    """Project build evidence to the sole durable compact mapping contract."""

    mappings: list[AlignmentMappingJson] = []
    seen: set[tuple[int, int, int | None, tuple[float, ...] | None]] = set()
    for line in lines:
        global_line_index = line["global_line_index"]
        for fragment in line.get("markdown_fragments", []):
            offsets = fragment.get("markdown_offsets")
            if not isinstance(offsets, dict):
                continue
            start = offsets.get("start")
            end = offsets.get("end")
            if not _is_non_bool_int(start) or not _is_non_bool_int(end) or start >= end:
                continue
            key = (start, end, global_line_index, None)
            if key in seen:
                continue
            seen.add(key)
            mappings.append(
                {
                    "markdown_start": start,
                    "markdown_end": end,
                    "global_pdf_line_index": global_line_index,
                }
            )

    normal_ranges = [
        (mapping["markdown_start"], mapping["markdown_end"]) for mapping in mappings
    ]
    mapped_geometry = [
        (
            mapping["markdown_start"],
            mapping["markdown_end"],
            pdf_lines_by_index[mapping["global_pdf_line_index"]].bbox_2d.to_list(),
        )
        for mapping in mappings
        if mapping["global_pdf_line_index"] is not None
        and mapping["global_pdf_line_index"] in pdf_lines_by_index
    ]
    inferred_count = 0
    for fragment in fragment_spans:
        covered = [
            (start, end)
            for start, end in normal_ranges
            if start < fragment.end and end > fragment.start
        ]
        for start, end in _uncovered_fragment_ranges(
            markdown_text=markdown_text,
            fragment=fragment,
            covered=covered,
        ):
            bbox = _inferred_bbox_for_fragment(
                fragment=fragment,
                markdown_start=start,
                markdown_end=end,
                page_index=page_index,
                pdf_lines_by_index=pdf_lines_by_index,
                mapped_geometry=mapped_geometry,
            )
            key = (start, end, None, tuple(bbox))
            if key in seen:
                continue
            seen.add(key)
            mappings.append(
                {
                    "markdown_start": start,
                    "markdown_end": end,
                    "global_pdf_line_index": None,
                    "page_index": page_index,
                    "inferred_bbox": bbox,
                }
            )
            inferred_count += 1
            mapped_geometry.append((start, end, bbox))
            normal_ranges.append((start, end))

    # OCR normalization may insert Markdown between admitted blocks. It still
    # belongs to this page, so infer bounded geometry across the complete span
    # owned by the page rather than leaving consumer-visible holes.
    if fragment_spans:
        admitted_start = (
            page_markdown_start
            if page_markdown_start is not None
            else min(fragment.start for fragment in fragment_spans)
        )
        admitted_end = (
            page_markdown_end
            if page_markdown_end is not None
            else max(fragment.end for fragment in fragment_spans)
        )
        cursor = admitted_start
        for covered_start, covered_end in sorted(
            (mapping["markdown_start"], mapping["markdown_end"]) for mapping in mappings
        ):
            if covered_start > cursor:
                trimmed = trim_text_span(markdown_text, cursor, covered_start)
                if trimmed is not None:
                    start, end = trimmed[0].start, trimmed[0].end
                    bbox = _inferred_bbox_for_fragment(
                        fragment=None,
                        markdown_start=start,
                        markdown_end=end,
                        page_index=page_index,
                        pdf_lines_by_index=pdf_lines_by_index,
                        mapped_geometry=mapped_geometry,
                    )
                    key = (start, end, None, tuple(bbox))
                    if key not in seen:
                        seen.add(key)
                        mappings.append(
                            {
                                "markdown_start": start,
                                "markdown_end": end,
                                "global_pdf_line_index": None,
                                "page_index": page_index,
                                "inferred_bbox": bbox,
                            }
                        )
                        inferred_count += 1
                        mapped_geometry.append((start, end, bbox))
            cursor = max(cursor, covered_end)
        if cursor < admitted_end:
            trimmed = trim_text_span(markdown_text, cursor, admitted_end)
            if trimmed is not None:
                start, end = trimmed[0].start, trimmed[0].end
                bbox = _inferred_bbox_for_fragment(
                    fragment=None,
                    markdown_start=start,
                    markdown_end=end,
                    page_index=page_index,
                    pdf_lines_by_index=pdf_lines_by_index,
                    mapped_geometry=mapped_geometry,
                )
                key = (start, end, None, tuple(bbox))
                if key not in seen:
                    mappings.append(
                        {
                            "markdown_start": start,
                            "markdown_end": end,
                            "global_pdf_line_index": None,
                            "page_index": page_index,
                            "inferred_bbox": bbox,
                        }
                    )
                    inferred_count += 1
    if inferred_count:
        logger.info(
            "alignment_inferred_fragment_geometry",
            extra={"page_index": page_index, "inferred_mapping_count": inferred_count},
        )
    mappings.sort(
        key=lambda item: (
            item["markdown_start"],
            item["markdown_end"],
            item["global_pdf_line_index"]
            if item["global_pdf_line_index"] is not None
            else 2**63,
        )
    )
    return mappings


def _page_summary_from_lines(
    *,
    page_index: int,
    line_number_index: _MarkdownLineNumberIndex,
    lines: list[AlignmentLineJson],
) -> AlignmentPageSummary:
    starts: list[int] = []
    ends: list[int] = []
    mapped_line_count = 0

    for line in lines:
        fragments = line.get("markdown_fragments")
        if not isinstance(fragments, list):
            continue
        line_had_mapping = False
        for fragment in fragments:
            if not isinstance(fragment, dict):
                continue
            offsets = fragment.get("markdown_offsets")
            if not isinstance(offsets, dict):
                continue
            start = offsets.get("start")
            end = offsets.get("end")
            if _is_non_bool_int(start) and _is_non_bool_int(end) and start < end:
                starts.append(start)
                ends.append(end)
                line_had_mapping = True
        if line_had_mapping:
            mapped_line_count += 1

    if not starts or not ends:
        return AlignmentPageSummary(
            page_index=page_index,
            mapped_line_count=mapped_line_count,
            markdown_start_offset=None,
            markdown_end_offset=None,
            markdown_start_line=None,
            markdown_end_line=None,
            confidence=None,
        )

    confidence = (
        "high"
        if mapped_line_count >= 5 or mapped_line_count / max(len(lines), 1) >= 0.5
        else "medium"
    )
    start_offset = min(starts)
    end_offset = max(ends)
    return AlignmentPageSummary(
        page_index=page_index,
        mapped_line_count=mapped_line_count,
        markdown_start_offset=start_offset,
        markdown_end_offset=end_offset,
        markdown_start_line=_markdown_line_number_for_char_offset(
            line_number_index,
            start_offset,
            is_end_offset=False,
        ),
        markdown_end_line=_markdown_line_number_for_char_offset(
            line_number_index,
            end_offset,
            is_end_offset=True,
        ),
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# Page-shard build orchestration
# ---------------------------------------------------------------------------


def _global_block_start_for_page(
    retained_block_starts: list[int],
    page_index: int,
) -> int:
    if page_index < 0 or page_index >= len(retained_block_starts):
        raise AlignmentBuildInvariantError(
            f"Alignment page {page_index} is outside OCR page blocks."
        )
    return retained_block_starts[page_index]


def _iter_required_pdf_line_index_pages(
    *,
    document_id: str,
    pdf_line_index: PdfLineIndex,
) -> Iterator[PdfLineIndex]:
    for page_index, _page in enumerate(pdf_line_index.pages):
        try:
            page_line_index = pdf_line_index.page_view(page_index)
        except KeyError as exc:
            raise AlignmentBuildInvariantError(
                "Alignment PDF line index pages must be contiguous and zero-based "
                f"for document_id={document_id!r}."
            ) from exc
        _required_pdf_page_meta(
            page_line_index,
            expected_page_index=page_index,
            document_id=document_id,
        )
        yield page_line_index


def _required_pdf_page_meta(
    pdf_line_index: PdfLineIndex,
    *,
    expected_page_index: int,
    document_id: str,
) -> PdfPageMeta:
    pages = pdf_line_index.pages
    if len(pages) != 1:
        raise AlignmentBuildInvariantError(
            "Alignment PDF page payload must contain exactly one page "
            f"for document_id={document_id!r}, page_index={expected_page_index}."
        )
    page_meta = pages[0]
    page_index = page_meta.page_index
    if not _is_non_bool_int(page_index) or page_index != expected_page_index:
        raise AlignmentBuildInvariantError(
            "Alignment PDF page payload has mismatched page_index "
            f"for document_id={document_id!r}: expected={expected_page_index}, "
            f"actual={page_index!r}."
        )
    return page_meta


def _build_alignment_shard_for_page(
    *,
    document_id: str,
    markdown_text: str,
    line_number_index: _MarkdownLineNumberIndex,
    ocr_blocks: OcrBlocksView,
    page_index: int,
    global_block_start: int,
    pipeline_generation_id: UUID,
    ocr_revision: int,
    pdf_line_index: PdfLineIndex,
    markdown_cursor: int,
    markdown_fallback_start: int | None,
    is_final_page: bool,
    unmatched_page_markdown_end: int,
) -> tuple[AlignmentPageShard, int]:
    """Build one page's block-window alignments, then serialize its shard."""
    bbox_index = build_selection_page_geometry_bbox_index(
        document_id,
        ocr_blocks,
        page_index=page_index,
        global_block_start=global_block_start,
    )

    # Fragment-span construction owns OCR-block/window line alignment; this
    # layer attaches those spans to stable page-shard records.
    def page_line_region_matcher(
        text: str,
        bbox_regions: Sequence[PdfRegion],
    ) -> list[LineRegion]:
        from doc_processing.layout.resolution.matching import match_text_to_line_regions

        return match_text_to_line_regions(
            text,
            pdf_line_index,
            bbox_regions=bbox_regions,
            topk=1,
        )

    fragment_spans, next_markdown_cursor = build_pdf_backed_page_fragment_spans(
        document_markdown=markdown_text,
        bbox_index=bbox_index,
        pdf_line_index=pdf_line_index,
        page_index=page_index,
        start_cursor=markdown_cursor,
        fallback_start=markdown_fallback_start,
        line_region_matcher=page_line_region_matcher,
    )
    if not fragment_spans and markdown_cursor < unmatched_page_markdown_end:
        page_meta = _required_pdf_page_meta(
            pdf_line_index,
            expected_page_index=page_index,
            document_id=document_id,
        )
        bbox = bounded_page_geometry_bbox(
            ocr_page=ocr_blocks[page_index],
            page_width=page_meta.width,
            page_height=page_meta.height,
            pdf_line_bboxes=[line.bbox_2d.to_list() for line in pdf_line_index.lines],
        )
        if bbox is not None:
            first_block = ocr_blocks[page_index][0] if ocr_blocks[page_index] else None
            block_index = first_block["index"] if first_block is not None else 0
            fallback_region: PdfBlockRegion = {
                "page_index": page_index,
                "block_index": block_index,
                "global_block_index": global_block_start,
                "bbox_2d": bbox,
                "polygon": [
                    [bbox[0], bbox[1]],
                    [bbox[2], bbox[1]],
                    [bbox[2], bbox[3]],
                    [bbox[0], bbox[3]],
                ],
                "text_excerpt": markdown_text[
                    markdown_cursor:unmatched_page_markdown_end
                ][:220],
                "coordinate_space": "pdf_page",
            }
            fragment_spans = [
                DocumentFragmentSpan(
                    start=markdown_cursor,
                    end=unmatched_page_markdown_end,
                    pdf_block_region=fallback_region,
                    ocr_block_region=None,
                    line_regions=(),
                    evidence_kind="coarse",
                )
            ]
            next_markdown_cursor = unmatched_page_markdown_end
    return (
        build_alignment_page_shard_from_fragments(
            document_id=document_id,
            page_index=page_index,
            pipeline_generation_id=pipeline_generation_id,
            ocr_revision=ocr_revision,
            markdown_text=markdown_text,
            line_number_index=line_number_index,
            pdf_line_index=pdf_line_index,
            fragment_spans=fragment_spans,
            page_markdown_start=markdown_cursor,
            page_markdown_end=(
                len(markdown_text) if is_final_page else next_markdown_cursor
            ),
        ),
        next_markdown_cursor,
    )


def iter_alignment_page_shards(
    *,
    document_id: str,
    source: AlignmentSourceSnapshot,
    pdf_line_index: PdfLineIndex,
    ocr_revision: int = 0,
) -> Iterator[AlignmentPageShard]:
    """Yield canonical page-sharded alignment JSON payloads.

    Build-time flow:
    1. retain the owning row pipeline generation for currentness validation;
    2. derive page-local views from the canonical PDF line index;
    3. build a page-local OCR geometry index;
    4. align OCR markdown fragments to candidate PDF lines;
    5. attach fragment offsets to line records and emit shard JSON.
    """
    markdown_text = source.content.markdown
    line_number_index = _MarkdownLineNumberIndex.build(markdown_text)
    ocr_blocks = source.content.borrow_blocks()
    retained_block_starts = retained_ocr_block_starts_by_page(ocr_blocks)
    pdf_page_count = len(pdf_line_index.pages)
    ocr_page_count = len(ocr_blocks)
    if pdf_page_count != ocr_page_count:
        raise AlignmentSourceUnsupportedError(
            "Alignment PDF/OCR page-count mismatch "
            f"document_id={document_id!r} "
            f"pdf_page_count={pdf_page_count} "
            f"ocr_page_count={ocr_page_count}."
        )

    markdown_cursor = 0
    previous_page_markdown_start: int | None = None
    try:
        owned_ranges = partition_markdown_across_ocr_pages(markdown_text, ocr_blocks)
    except CompactAlignmentRebuildError as exc:
        raise AlignmentSourceUnsupportedError(
            f"Alignment Markdown page ownership failed for document_id={document_id!r}."
        ) from exc

    for page_index, page_line_index in enumerate(
        _iter_required_pdf_line_index_pages(
            document_id=document_id,
            pdf_line_index=pdf_line_index,
        )
    ):
        page_markdown_start = markdown_cursor
        shard, markdown_cursor = _build_alignment_shard_for_page(
            document_id=document_id,
            markdown_text=markdown_text,
            line_number_index=line_number_index,
            ocr_blocks=ocr_blocks,
            page_index=page_index,
            global_block_start=_global_block_start_for_page(
                retained_block_starts,
                page_index,
            ),
            pipeline_generation_id=source.pipeline_generation_id,
            ocr_revision=ocr_revision,
            pdf_line_index=page_line_index,
            markdown_cursor=markdown_cursor,
            markdown_fallback_start=previous_page_markdown_start,
            is_final_page=page_index == pdf_page_count - 1,
            unmatched_page_markdown_end=owned_ranges[page_index].end,
        )
        previous_page_markdown_start = page_markdown_start
        yield shard


def build_alignment_page_shard_from_fragments(
    *,
    document_id: str,
    page_index: int,
    pipeline_generation_id: UUID,
    ocr_revision: int = 0,
    markdown_text: str,
    pdf_line_index: PdfLineIndex,
    fragment_spans: list[DocumentFragmentSpan],
    line_number_index: _MarkdownLineNumberIndex | None = None,
    page_markdown_start: int | None = None,
    page_markdown_end: int | None = None,
) -> AlignmentPageShard:
    """Serialize fragment spans into the stable selection page-shard contract."""
    line_records_by_index: dict[int, _BuiltAlignmentLineJson] = {}
    pdf_lines_by_index: dict[int, PdfLine] = {}
    for line in pdf_line_index.lines:
        global_line_index = line.global_line_index
        if not _is_non_bool_int(global_line_index):
            raise AlignmentBuildInvariantError(
                "Alignment PDF line record has malformed global_line_index "
                f"{global_line_index!r} for page {page_index}."
            )
        pdf_lines_by_index[global_line_index] = line
        line_records_by_index[global_line_index] = _line_record_from_pdf_line(line)

    _attach_fragment_spans_to_pdf_line_records(
        markdown_text=markdown_text,
        fragment_spans=fragment_spans,
        line_records_by_index=line_records_by_index,
        pdf_lines_by_index=pdf_lines_by_index,
        page_index=page_index,
    )
    lines = _finalize_line_records(line_records_by_index)
    mappings = _compact_mappings_from_lines(
        markdown_text=markdown_text,
        page_index=page_index,
        lines=lines,
        fragment_spans=fragment_spans,
        pdf_lines_by_index=pdf_lines_by_index,
        page_markdown_start=page_markdown_start,
        page_markdown_end=page_markdown_end,
    )
    _required_pdf_page_meta(
        pdf_line_index,
        expected_page_index=page_index,
        document_id=document_id,
    )
    alignment_json: AlignmentPageShardJson = {
        "version": ALIGNMENT_SHARD_VERSION,
        "mappings": mappings,
    }

    return AlignmentPageShard(
        page_index=page_index,
        alignment_json=alignment_json,
        pipeline_generation_id=pipeline_generation_id,
        ocr_revision=ocr_revision,
        pdf_line_index=pdf_line_index,
        markdown_text=markdown_text,
    )
