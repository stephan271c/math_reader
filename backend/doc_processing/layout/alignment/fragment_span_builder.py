from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..artifacts.bbox_index import (
    DocumentBboxIndex,
    IndexedOcrBlock,
    PageLocalBboxIndex,
    block_positions_for_page,
)
from .candidate_lines import PageLineGeometryEvidence
from .fragment_interpolation import (
    fragment_owner_region,
    interpolated_fragment_spans,
    line_region_from_candidate,
    resolve_unanchored_segment,
)
from ..geometry import block_to_pdf_region, required_page_meta_by_index
from ..layout_region_types import (
    CandidateLine,
    LineSpanCandidate,
    DocumentFragmentSpan,
    LineRegion,
    MarkdownBlockSpan,
    OcrBlockRegion,
    PdfBlockRegion,
    PdfRegion,
    TextDocumentFragmentSpan,
    block_to_ocr_region,
)
from .line_match_modes import is_fuzzy_line_anchor, is_strong_line_anchor
from .line_candidate_selection import select_monotonic_line_candidates
from .line_span_candidates import (
    line_span_candidates_for_lines,
    try_exact_line_mapping,
)
from ..artifacts.pdf_line_index import PdfLineIndex, normalize_geometry_match_text
from .ordered_context import PreparedContextProjection
from doc_processing.matching.text_spans import (
    PreparedStrictTextSearch,
)
from doc_processing.matching.tokens import TokenRange, TokenWindow, TokenizedText
from doc_processing.selection.compact_page_ownership import AcceptedExactBlockOccurrence


@dataclass(frozen=True, slots=True)
class _PageTokenSource:
    """One safely sliceable token source for overlapping block windows."""

    raw_start: int
    tokenized: TokenizedText
    token_starts: tuple[int, ...]
    token_ends: tuple[int, ...]

    @classmethod
    def build(
        cls,
        document_markdown: str,
        block_spans: Sequence[MarkdownBlockSpan],
    ) -> _PageTokenSource:
        raw_start = block_spans[0].start
        raw_end = block_spans[-1].end
        tokenized = TokenizedText.from_text(
            document_markdown[raw_start:raw_end],
            normalize_geometry_match_text,
        )
        return cls(
            raw_start=raw_start,
            tokenized=tokenized,
            token_starts=tuple(token.raw_start for token in tokenized.tokens),
            token_ends=tuple(token.raw_end for token in tokenized.tokens),
        )

    def window_for(self, raw_start: int, raw_end: int) -> TokenWindow | None:
        local_start = raw_start - self.raw_start
        local_end = raw_end - self.raw_start
        text = self.tokenized.text
        if not (0 <= local_start <= local_end <= len(text)):
            return None

        def splits_non_whitespace_run(offset: int) -> bool:
            return (
                0 < offset < len(text)
                and not text[offset - 1].isspace()
                and not text[offset].isspace()
            )

        if splits_non_whitespace_run(local_start) or splits_non_whitespace_run(
            local_end
        ):
            return None

        token_start = bisect_left(self.token_starts, local_start)
        token_end = bisect_right(self.token_ends, local_end)
        return TokenWindow(
            source=self.tokenized,
            token_range=TokenRange(token_start, token_end),
        )


def _window_alignment_is_weak(fragments: list[DocumentFragmentSpan]) -> bool:
    if not fragments:
        return True

    strong_anchors = 0
    fuzzy_anchors = 0
    for fragment in fragments:
        for line_region in fragment.line_regions:
            if not isinstance(line_region, dict):
                continue
            if is_strong_line_anchor(line_region):
                strong_anchors += 1
            elif is_fuzzy_line_anchor(line_region):
                fuzzy_anchors += 1
    return strong_anchors == 0


# ---------------------------------------------------------------------------
# PDF-line to markdown-fragment alignment
# ---------------------------------------------------------------------------


def _align_block_line_fragments(
    *,
    document_markdown: str,
    block_spans: list[MarkdownBlockSpan],
    candidate_groups: list[list[CandidateLine]],
    pdf_region_for_block: Callable[[IndexedOcrBlock], PdfBlockRegion],
    page_token_source: _PageTokenSource | None = None,
    context_projection: PreparedContextProjection | None = None,
) -> list[DocumentFragmentSpan]:
    if not block_spans:
        return []

    window_start = block_spans[0].start
    window_end = block_spans[-1].end
    lines = [line for group in candidate_groups for line in group]
    if not lines:
        return []

    if page_token_source is None:
        token_window = None
        token_source_start = window_start
    else:
        token_window = page_token_source.window_for(window_start, window_end)
        token_source_start = page_token_source.raw_start
    if token_window is None:
        tokenized_block = TokenizedText.from_text(
            document_markdown[window_start:window_end],
            normalize_geometry_match_text,
        )
        token_window = tokenized_block.full_window
        token_source_start = window_start
    if not token_window.has_tokens:
        return []

    exact_mapping = try_exact_line_mapping(lines, token_window=token_window)
    monotonic_mapping: list[LineSpanCandidate | None] = list(exact_mapping or [])
    candidates_by_line = []
    if exact_mapping is None:
        candidates_by_line = line_span_candidates_for_lines(
            lines,
            line_offsets=range(len(lines)),
            token_window=token_window,
        )
        monotonic_mapping = select_monotonic_line_candidates(candidates_by_line)

    segment_start = 0
    while segment_start < len(monotonic_mapping):
        if monotonic_mapping[segment_start] is not None:
            segment_start += 1
            continue
        segment_end = segment_start
        while (
            segment_end < len(monotonic_mapping)
            and monotonic_mapping[segment_end] is None
        ):
            segment_end += 1

        left_boundary = token_window.start_token
        right_boundary = token_window.end_token
        if segment_start > 0:
            previous_candidate = monotonic_mapping[segment_start - 1]
            if previous_candidate is not None:
                left_boundary = previous_candidate.token_end
        if (
            segment_end < len(monotonic_mapping)
            and (next_candidate := monotonic_mapping[segment_end]) is not None
        ):
            right_boundary = next_candidate.token_start

        # This is the block-window interpolation layer: unresolved lines are
        # retried only inside the token bounds supplied by neighboring anchors.
        resolved_segment = resolve_unanchored_segment(
            segment_indices=list(range(segment_start, segment_end)),
            lines=lines,
            ordinary_candidates_by_line=candidates_by_line,
            token_window=token_window,
            left_boundary=left_boundary,
            right_boundary=right_boundary,
        )
        for line_index, candidate in zip(
            range(segment_start, segment_end), resolved_segment, strict=True
        ):
            if candidate is not None:
                monotonic_mapping[line_index] = candidate
        segment_start = segment_end

    projection = context_projection or PreparedContextProjection(document_markdown)
    fragments = []
    unresolved: list[int] = []
    for line_index, (line, candidate) in enumerate(
        zip(lines, monotonic_mapping, strict=True)
    ):
        if candidate is None:
            unresolved.append(line_index)
            continue
        if unresolved:
            fragments.extend(
                interpolated_fragment_spans(
                    block_start=window_start,
                    block_end=window_end,
                    block_spans=block_spans,
                    lines=lines,
                    unresolved_line_indices=unresolved,
                    selected=monotonic_mapping,
                    token_window=token_window,
                    token_source_start=token_source_start,
                    pdf_region_for_block=pdf_region_for_block,
                )
            )
            unresolved = []

        candidate_start = token_source_start + candidate.raw_start
        candidate_end = token_source_start + candidate.raw_end
        context = projection.project(
            block_spans=block_spans,
            core_start=candidate_start,
            core_end=candidate_end,
            pdf_text=line.line.text,
        )
        fragment_start = context.envelope.start
        fragment_end = context.envelope.end
        fragments.append(
            DocumentFragmentSpan(
                start=fragment_start,
                end=fragment_end,
                pdf_block_region=fragment_owner_region(
                    fragment_start,
                    fragment_end,
                    block_spans,
                    pdf_region_for_block,
                ),
                ocr_block_region=None,
                line_regions=(
                    line_region_from_candidate(
                        line,
                        mode=candidate.mode,
                    ),
                ),
                evidence_kind="hybrid_core_envelope",
                occurrence_core=context.core,
                envelope_kind=context.envelope_kind,
            )
        )

    if unresolved:
        fragments.extend(
            interpolated_fragment_spans(
                block_start=window_start,
                block_end=window_end,
                block_spans=block_spans,
                lines=lines,
                unresolved_line_indices=unresolved,
                selected=monotonic_mapping,
                token_window=token_window,
                token_source_start=token_source_start,
                pdf_region_for_block=pdf_region_for_block,
            )
        )

    if fragments:
        fragments.sort(key=lambda fragment: (fragment.start, fragment.end))
        return fragments

    return []


def _window_alignment_score(
    fragments: list[DocumentFragmentSpan],
) -> tuple[int, ...]:
    anchors = 0
    lines = 0
    covered_chars = 0
    for fragment in fragments:
        scoring_span = fragment.occurrence_core or fragment
        covered_chars += max(0, scoring_span.end - scoring_span.start)
        for line_region in fragment.line_regions:
            if not isinstance(line_region, dict):
                continue
            lines += 1
            if is_strong_line_anchor(line_region, include_fuzzy=True):
                anchors += 1
    return anchors, lines, covered_chars


def _find_block_span_forward_first(
    markdown_text: str,
    content: str,
    *,
    cursor: int,
    fallback_start: int | None,
    prepared_search: PreparedStrictTextSearch | None = None,
) -> tuple[int, int] | None:
    """Strictly match after the cursor, then within the earlier fallback interval."""

    search = prepared_search or PreparedStrictTextSearch(markdown_text)
    span = search.find_span(
        content,
        start_at=cursor,
    )
    if span is not None:
        return span
    if fallback_start is None:
        return None

    clamped_fallback_start = max(0, min(fallback_start, len(markdown_text)))
    clamped_cursor = max(0, min(cursor, len(markdown_text)))
    if clamped_fallback_start >= clamped_cursor:
        return None
    return search.find_span(
        content,
        start_at=clamped_fallback_start,
        end_at=clamped_cursor,
    )


# ---------------------------------------------------------------------------
# Public fragment-span builders
# ---------------------------------------------------------------------------


def build_pdf_backed_document_fragment_spans(
    document_markdown: str,
    bbox_index: DocumentBboxIndex | None,
    pdf_line_index: PdfLineIndex,
    *,
    line_region_matcher: Callable[[str, Sequence[PdfRegion]], list[LineRegion]]
    | None = None,
) -> list[DocumentFragmentSpan]:
    """Build markdown spans backed by OCR blocks and rendered PDF line geometry."""
    if not document_markdown or bbox_index is None:
        return []

    page_meta = required_page_meta_by_index(pdf_line_index)
    block_spans: list[MarkdownBlockSpan] = []
    cursor = 0
    prepared_search = PreparedStrictTextSearch(document_markdown)

    for block in bbox_index["blocks"]:
        content = block["content"]
        if not content.strip():
            continue

        block_span = _find_block_span_forward_first(
            document_markdown,
            content,
            cursor=cursor,
            fallback_start=None,
            prepared_search=prepared_search,
        )
        if block_span is None:
            continue

        start, end = block_span
        cursor = max(cursor, end)
        block_spans.append(MarkdownBlockSpan(block=block, start=start, end=end))

    page_to_positions: dict[int, list[int]] = {}
    for position, block_span in enumerate(block_spans):
        page_to_positions.setdefault(int(block_span.block["page_index"]), []).append(
            position
        )

    fragments: list[DocumentFragmentSpan] = []
    for page_index in sorted(page_to_positions):
        page_block_spans = [
            block_spans[position] for position in page_to_positions[page_index]
        ]
        fragments.extend(
            align_ordered_block_spans(
                document_markdown=document_markdown,
                block_spans=page_block_spans,
                pdf_line_index=pdf_line_index,
                page_meta=page_meta,
                line_region_matcher=line_region_matcher,
            )
        )

    return fragments


def build_text_document_fragment_spans(
    document_markdown: str,
    bbox_index: DocumentBboxIndex | None,
) -> list[TextDocumentFragmentSpan]:
    if not document_markdown or bbox_index is None:
        return []

    block_spans: list[MarkdownBlockSpan] = []
    cursor = 0
    prepared_search = PreparedStrictTextSearch(document_markdown)
    for block in bbox_index["blocks"]:
        content = block["content"]
        if not content.strip():
            continue

        block_span = _find_block_span_forward_first(
            document_markdown,
            content,
            cursor=cursor,
            fallback_start=None,
            prepared_search=prepared_search,
        )
        if block_span is None:
            continue

        start, end = block_span
        cursor = max(cursor, end)
        block_spans.append(MarkdownBlockSpan(block=block, start=start, end=end))

    return align_text_ordered_block_spans(block_spans=block_spans)


def _block_spans_for_page(
    *,
    document_markdown: str,
    bbox_index: PageLocalBboxIndex,
    page_index: int,
    start_cursor: int,
    fallback_start: int | None = None,
    accepted_block_occurrences: Sequence[AcceptedExactBlockOccurrence] = (),
    prepared_search: PreparedStrictTextSearch | None = None,
) -> tuple[list[MarkdownBlockSpan], int]:
    block_spans: list[MarkdownBlockSpan] = []
    cursor = start_cursor
    search = prepared_search or PreparedStrictTextSearch(document_markdown)
    occurrences_by_sequence = {
        occurrence.page_block_seq: occurrence
        for occurrence in accepted_block_occurrences
    }

    page_block_indices = block_positions_for_page(bbox_index, page_index)
    for local_block_index in page_block_indices:
        block = bbox_index["blocks"][local_block_index]
        content = block["content"]
        if not content.strip():
            continue

        occurrence = occurrences_by_sequence.get(block["page_block_seq"])
        block_span = (
            occurrence.span_for_forward_search(content, cursor=cursor)
            if occurrence is not None
            else None
        )
        if block_span is None:
            block_span = _find_block_span_forward_first(
                document_markdown,
                content,
                cursor=cursor,
                fallback_start=fallback_start,
                prepared_search=search,
            )
        if block_span is None:
            continue

        start, end = block_span
        cursor = max(cursor, end)
        block_spans.append(MarkdownBlockSpan(block=block, start=start, end=end))

    return block_spans, cursor


def align_ordered_block_spans(
    *,
    document_markdown: str,
    block_spans: list[MarkdownBlockSpan],
    pdf_line_index: PdfLineIndex,
    page_meta: dict[int, dict[str, float]],
    line_region_matcher: Callable[[str, Sequence[PdfRegion]], list[LineRegion]]
    | None = None,
) -> list[DocumentFragmentSpan]:
    """Align ordered OCR block spans to PDF line fragments without crossing pages."""
    block_regions = tuple(
        block_to_pdf_region(block_span.block, page_meta) for block_span in block_spans
    )
    geometry_evidence = (
        PageLineGeometryEvidence.build(
            pdf_line_index,
            [region for region in block_regions if region is not None],
        )
        if all(region is not None for region in block_regions)
        else None
    )
    region_by_block_key = {
        (
            int(block_span.block["page_index"]),
            int(block_span.block["global_block_index"]),
        ): region
        for block_span, region in zip(block_spans, block_regions, strict=True)
        if region is not None
    }

    def pdf_region_for_block(block: IndexedOcrBlock) -> PdfBlockRegion:
        block_key = (int(block["page_index"]), int(block["global_block_index"]))
        try:
            return region_by_block_key[block_key]
        except KeyError as exc:
            raise ValueError("PDF block region was not precomputed") from exc

    page_token_source: _PageTokenSource | None = None
    context_projection = PreparedContextProjection(document_markdown)

    def align_positions(
        positions: Sequence[int],
        *,
        shared_source: _PageTokenSource | None = None,
    ) -> list[DocumentFragmentSpan]:
        if geometry_evidence is None:
            return []
        return _align_block_line_fragments(
            document_markdown=document_markdown,
            block_spans=[block_spans[position] for position in positions],
            candidate_groups=geometry_evidence.candidate_line_groups(positions),
            pdf_region_for_block=pdf_region_for_block,
            page_token_source=shared_source,
            context_projection=context_projection,
        )

    fragments: list[DocumentFragmentSpan] = []
    consumed_positions: set[int] = set()
    local_index = 0

    while local_index < len(block_spans):
        position = local_index
        if position in consumed_positions:
            local_index += 1
            continue

        best_positions = [position]
        best_window = [block_spans[position]]
        best_fragments = align_positions(best_positions)
        best_score = _window_alignment_score(best_fragments)
        single_score = best_score

        if _window_alignment_is_weak(best_fragments):
            candidate_windows: list[tuple[list[int], list[MarkdownBlockSpan]]] = []
            # Adjacent OCR blocks often split one rendered paragraph or formula;
            # only expand the window when the single-block line anchors are weak.
            for size in (2, 3):
                for start_local in range(
                    max(0, local_index - size + 1),
                    min(local_index + 1, len(block_spans) - size + 1),
                ):
                    end_local = start_local + size
                    if not (start_local <= local_index < end_local):
                        continue
                    window_positions = list(range(start_local, end_local))
                    if any(
                        window_position in consumed_positions
                        for window_position in window_positions
                    ):
                        continue
                    candidate_windows.append(
                        (
                            window_positions,
                            [
                                block_spans[window_position]
                                for window_position in window_positions
                            ],
                        )
                    )

            if candidate_windows and page_token_source is None:
                page_token_source = _PageTokenSource.build(
                    document_markdown,
                    block_spans,
                )
            for candidate_positions, candidate_window in candidate_windows:
                candidate_fragments = align_positions(
                    candidate_positions,
                    shared_source=page_token_source,
                )
                candidate_score = _window_alignment_score(candidate_fragments)
                if candidate_score > best_score:
                    best_positions = candidate_positions
                    best_window = candidate_window
                    best_fragments = candidate_fragments
                    best_score = candidate_score

        use_expanded_window = len(best_window) > 1 and best_score > single_score
        if best_fragments and (
            not _window_alignment_is_weak(best_fragments) or use_expanded_window
        ):
            fragments.extend(best_fragments)
            consumed_positions.update(best_positions)
            local_index = max(
                local_index + 1,
                best_positions[-1] + 1,
            )
            continue

        block_span = block_spans[position]
        pdf_block_region = block_regions[position]
        ocr_block_region: OcrBlockRegion | None = None
        if pdf_block_region is None:
            ocr_block_region = block_to_ocr_region(block_span.block)
        content = block_span.block["content"]
        line_regions = (
            tuple(line_region_matcher(str(content), [pdf_block_region]))
            if line_region_matcher is not None and pdf_block_region is not None
            else ()
        )
        fragments.append(
            DocumentFragmentSpan(
                start=block_span.start,
                end=block_span.end,
                pdf_block_region=pdf_block_region,
                ocr_block_region=ocr_block_region,
                line_regions=line_regions,
                evidence_kind="coarse",
            )
        )
        consumed_positions.add(position)
        local_index += 1

    return fragments


def align_text_ordered_block_spans(
    *,
    block_spans: list[MarkdownBlockSpan],
) -> list[TextDocumentFragmentSpan]:
    fragments: list[TextDocumentFragmentSpan] = []
    for block_span in block_spans:
        fragments.append(
            TextDocumentFragmentSpan(
                start=block_span.start,
                end=block_span.end,
                ocr_block_region=block_to_ocr_region(block_span.block),
            )
        )
    return fragments


def build_pdf_backed_page_fragment_spans(
    *,
    document_markdown: str,
    bbox_index: PageLocalBboxIndex | None,
    pdf_line_index: PdfLineIndex,
    page_index: int,
    start_cursor: int,
    fallback_start: int | None = None,
    accepted_block_occurrences: Sequence[AcceptedExactBlockOccurrence] = (),
    prepared_search: PreparedStrictTextSearch | None = None,
    line_region_matcher: Callable[[str, Sequence[PdfRegion]], list[LineRegion]]
    | None = None,
) -> tuple[list[DocumentFragmentSpan], int]:
    if not document_markdown or bbox_index is None:
        return [], start_cursor

    page_meta = required_page_meta_by_index(pdf_line_index)
    block_spans, next_cursor = _block_spans_for_page(
        document_markdown=document_markdown,
        bbox_index=bbox_index,
        page_index=page_index,
        start_cursor=start_cursor,
        fallback_start=fallback_start,
        accepted_block_occurrences=accepted_block_occurrences,
        prepared_search=prepared_search,
    )
    if not block_spans:
        return [], next_cursor

    return (
        align_ordered_block_spans(
            document_markdown=document_markdown,
            block_spans=block_spans,
            pdf_line_index=pdf_line_index,
            page_meta=page_meta,
            line_region_matcher=line_region_matcher,
        ),
        next_cursor,
    )


def build_text_page_fragment_spans(
    *,
    document_markdown: str,
    bbox_index: PageLocalBboxIndex | None,
    page_index: int,
    start_cursor: int,
    fallback_start: int | None = None,
    accepted_block_occurrences: Sequence[AcceptedExactBlockOccurrence] = (),
    prepared_search: PreparedStrictTextSearch | None = None,
) -> tuple[list[TextDocumentFragmentSpan], int]:
    if not document_markdown or bbox_index is None:
        return [], start_cursor

    block_spans, next_cursor = _block_spans_for_page(
        document_markdown=document_markdown,
        bbox_index=bbox_index,
        page_index=page_index,
        start_cursor=start_cursor,
        fallback_start=fallback_start,
        accepted_block_occurrences=accepted_block_occurrences,
        prepared_search=prepared_search,
    )
    return align_text_ordered_block_spans(block_spans=block_spans), next_cursor
