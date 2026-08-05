"""Layout alignment scenario tests.

Scenario map:
- candidate mode contracts for exact/prefix/suffix, compact, gapped-edge, and
  fuzzy anchors;
- monotonic guard behavior through ordered block-window alignment;
- bounded anchor interpolation as separate inferred line-region behavior.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from dataclasses import fields
import inspect
import math
import textwrap
from typing import Any, get_type_hints

import pymupdf
import pytest

import doc_processing.layout.alignment.fragment_span_builder as fragment_builder_module
import doc_processing.layout.resolution.resolver as layout_regions_module
import doc_processing.layout.resolution.matching as matching_module
from doc_processing.layout.alignment.fragment_interpolation import (
    line_region_from_candidate,
)
from doc_processing.layout.alignment.fragment_span_builder import (
    build_pdf_backed_document_fragment_spans,
    build_pdf_backed_page_fragment_spans,
)
from doc_processing.layout.artifacts.bbox_index import (
    build_document_statement_bbox_index,
    build_selection_page_geometry_bbox_index,
)
from doc_processing.layout.artifacts.ocr_blocks import OcrTextBlock
from doc_processing.layout.alignment.line_span_candidates import (
    gapped_edge_line_span_candidates,
    line_span_candidates_for_window,
)
from doc_processing.layout.alignment.line_match_modes import (
    line_match_kind_from_candidate_mode,
    line_match_kind_from_region_source_mode,
    parse_line_candidate_mode,
)
from doc_processing.layout.layout_region_types import (
    AnchorCandidate,
    CandidateLine,
    DocumentFragmentSpan,
    PdfRegion,
    QueryUnit,
)
from doc_processing.layout.resolution.matching import (
    _AnchorSelectionState,
    _select_anchor_candidates,
    _select_anchor_sequence,
    _split_query_units,
    match_text_to_line_regions,
)
from doc_processing.layout.resolution.resolver import LayoutRegionResolver
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLine,
    PdfLineIndex,
    build_pdf_line_index,
    normalize_geometry_match_text,
)
from doc_processing.selection.shards import (
    AlignmentFragmentReadModel,
    AlignmentLineReadModel,
    SelectionAlignmentIndex,
)
from doc_processing.matching.tokens import TokenizedText


def _bbox_values(bbox: list[float] | PdfRect) -> list[float]:
    return bbox.to_list() if isinstance(bbox, PdfRect) else bbox


def _union_bbox(*bboxes: list[float] | PdfRect | None) -> list[float]:
    filtered = [bbox for bbox in bboxes if bbox is not None]
    assert filtered
    return [
        min(_bbox_values(bbox)[0] for bbox in filtered),
        min(_bbox_values(bbox)[1] for bbox in filtered),
        max(_bbox_values(bbox)[2] for bbox in filtered),
        max(_bbox_values(bbox)[3] for bbox in filtered),
    ]


def _ocr_1000_bbox_from_pdf_bbox(
    line_index: PdfLineIndex, bbox: list[float] | PdfRect
) -> list[int]:
    page = line_index.pages[0]
    values = _bbox_values(bbox)
    return [
        math.floor(values[0] / page.width * 1000.0),
        math.floor(values[1] / page.height * 1000.0),
        math.ceil(values[2] / page.width * 1000.0),
        math.ceil(values[3] / page.height * 1000.0),
    ]


def _ocr_block(
    *,
    index: int,
    content: str,
    bbox_2d: list[int],
    native_label: str = "paragraph",
) -> OcrTextBlock:
    bbox = list(bbox_2d)
    return {
        "index": index,
        "label": "text",
        "native_label": native_label,
        "bbox_2d": bbox,
        "polygon": [
            [bbox[0], bbox[1]],
            [bbox[2], bbox[1]],
            [bbox[2], bbox[3]],
            [bbox[0], bbox[3]],
        ],
        "content": content,
    }


def _build_pdf(lines: list[str]) -> PdfLineIndex:
    document = pymupdf.open()
    page = document.new_page(width=360, height=400)
    y = 72.0
    for line in lines:
        page.insert_text((48, y), line, fontsize=12)
        y += 18.0
    pdf_bytes = document.tobytes()
    document.close()

    line_index = build_pdf_line_index(pdf_bytes)
    return line_index


def _pdf_line(
    *,
    text: str,
    bbox_2d: list[float] | None = None,
    page_index: int = 0,
    block_index: int = 0,
    line_index: int = 0,
    global_line_index: int = 0,
) -> PdfLine:
    return PdfLine(
        page_index=page_index,
        block_index=block_index,
        line_index=line_index,
        global_line_index=global_line_index,
        bbox_2d=PdfRect.from_bbox(bbox_2d or [0, 0, 100, 20]),
        text=text,
        norm=normalize_geometry_match_text(text),
    )


def _anchor(
    start: int,
    end: int,
    score: float,
    *,
    contained: int = 0,
) -> AnchorCandidate:
    return AnchorCandidate(
        query_unit_index=-1,
        start_index=start,
        end_index=end,
        anchor_score=score,
        match_score={"composite": score},
        contained_line_count=contained,
        spatial_score=1.0,
    )


def test_anchor_selection_prefers_a_monotonic_multi_anchor_sequence() -> None:
    single_hull = _anchor(0, 2, 100.0)
    first = _anchor(0, 0, 1.0)
    overlapping = _anchor(0, 1, 90.0)
    second = _anchor(1, 1, 1.0)

    selected = _select_anchor_candidates([[single_hull, first], [overlapping, second]])

    assert selected == [first, second]


def test_anchor_selection_uses_score_containment_span_and_stable_ties() -> None:
    lower_score = _anchor(0, 0, 1.0)
    higher_score = _anchor(1, 1, 2.0)
    selected = _select_anchor_candidates([[lower_score, higher_score]])
    assert selected == [higher_score]

    uncontained = _anchor(0, 0, 2.0)
    contained = _anchor(1, 1, 2.0, contained=1)
    selected = _select_anchor_candidates([[uncontained, contained]])
    assert selected == [contained]

    narrow = _anchor(0, 0, 2.0, contained=1)
    wide = _anchor(0, 2, 2.0, contained=1)
    selected = _select_anchor_candidates([[narrow, wide]])
    assert selected == [wide]

    tied_first = _anchor(0, 1, 2.0, contained=1)
    tied_second = _anchor(0, 1, 2.0, contained=1)
    selected = _select_anchor_candidates([[tied_first, tied_second]])
    assert selected[0] is tied_first


def test_anchor_sequence_delegates_prepared_candidates_to_compact_selector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = ast.parse(textwrap.dedent(inspect.getsource(_select_anchor_sequence)))
    entry_point = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_select_anchor_sequence"
    )

    # A local cached solver would let the active entry point bypass the compact
    # helper while leaving that helper (and its structural test) untouched. Do
    # not reject unrelated local preparation helpers.
    assert not any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and (
            node.name == "solve"
            or any(
                (isinstance(decorator, ast.Name) and decorator.id == "lru_cache")
                or (
                    isinstance(decorator, ast.Call)
                    and isinstance(decorator.func, ast.Name)
                    and decorator.func.id == "lru_cache"
                )
                for decorator in node.decorator_list
            )
        )
        for node in ast.walk(entry_point)
        if node is not entry_point
    )
    final_return = entry_point.body[-1]
    assert isinstance(final_return, ast.Return)
    assert isinstance(final_return.value, ast.Call)
    assert isinstance(final_return.value.func, ast.Name)
    assert final_return.value.func.id == "_select_anchor_candidates"

    group = [
        CandidateLine(
            line=_pdf_line(text=f"line {index}", global_line_index=index),
            group_index=0,
            line_index_in_group=index,
            spatial_score=1.0,
            geometry_relation="contained",
        )
        for index in range(3)
    ]
    query_units = [
        QueryUnit(text="first", norm="first"),
        QueryUnit(text="second", norm="second"),
    ]
    generated = {
        "first": [_anchor(0, 0, 1.0)],
        "second": [_anchor(1, 1, 1.0)],
    }
    monkeypatch.setattr(
        matching_module,
        "_line_anchor_candidates_for_unit",
        lambda unit, _group: generated[unit.text],
    )
    delegated_candidates: list[list[AnchorCandidate]] = []

    def select_prepared_candidates(
        candidates_by_unit: Sequence[Sequence[AnchorCandidate]],
    ) -> list[AnchorCandidate]:
        delegated_candidates.extend(
            list(candidates) for candidates in candidates_by_unit
        )
        return [delegated_candidates[1][0], delegated_candidates[0][0]]

    monkeypatch.setattr(
        matching_module,
        "_select_anchor_candidates",
        select_prepared_candidates,
    )

    selected = _select_anchor_sequence(group, query_units)

    assert [
        [
            (item.query_unit_index, item.start_index, item.end_index)
            for item in candidates
        ]
        for candidates in delegated_candidates
    ] == [
        [(0, 0, 0)],
        [(1, 1, 1)],
    ]
    assert selected[0] is delegated_candidates[1][0]
    assert selected[1] is delegated_candidates[0][0]


def test_cached_anchor_states_do_not_retain_or_rescan_suffix_paths() -> None:
    tree = ast.parse(textwrap.dedent(inspect.getsource(_select_anchor_candidates)))
    solve = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "solve"
    )

    # Exact cached fields reject complete suffixes even when their construction or
    # rescanning is hidden in a helper rather than spelled as a tuple inside solve.
    assert tuple(field.name for field in fields(_AnchorSelectionState)) == (
        "anchor_count",
        "total_score",
        "contained_anchor_count",
        "first_start",
        "last_end",
        "candidate",
        "next_start",
    )
    assert get_type_hints(_AnchorSelectionState) == {
        "anchor_count": int,
        "total_score": float,
        "contained_anchor_count": int,
        "first_start": int | None,
        "last_end": int | None,
        "candidate": AnchorCandidate | None,
        "next_start": int,
    }
    assert ast.unparse(solve.returns) == "_AnchorSelectionState"


def test_zero_anchor_direct_fallback_reuses_candidate_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "Direct fallback sentence."
    line_index = _build_pdf([text])
    line = line_index.lines[0]
    bbox_regions: list[PdfRegion] = [
        {
            "page_index": 0,
            "bbox_2d": line.bbox_2d.to_list(),
            "coordinate_space": "pdf_page",
        }
    ]
    geometry_scans = 0
    original = matching_module.candidate_line_groups

    def counted_groups(*args: object, **kwargs: object) -> object:
        nonlocal geometry_scans
        geometry_scans += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(matching_module, "candidate_line_groups", counted_groups)
    monkeypatch.setattr(matching_module, "_select_anchor_sequence", lambda *_args: [])

    regions = match_text_to_line_regions(
        text,
        line_index,
        bbox_regions=bbox_regions,
        topk=1,
    )

    assert geometry_scans == 1
    assert [region["global_line_index"] for region in regions] == [0]


def test_candidate_line_matches_markdown_using_normalized_pdf_text() -> None:
    raw_text = "α-\nBeta ≤ gamma"
    markdown = "\\alpha Beta <= \\gamma"
    candidate_line = CandidateLine(
        line=_pdf_line(text=raw_text),
        group_index=0,
        line_index_in_group=0,
        spatial_score=1.0,
        geometry_relation="contained",
    )
    token_window = TokenizedText.from_text(
        markdown, normalize_geometry_match_text
    ).full_window

    candidates = line_span_candidates_for_window(
        candidate_line,
        line_offset=0,
        token_window=token_window,
    )

    assert candidates[0].mode == "full"
    assert markdown[candidates[0].raw_start : candidates[0].raw_end] == markdown


def test_line_candidate_modes_are_strict_and_interpolation_is_separate() -> None:
    valid_modes = [
        "full",
        "compact_full",
        "prefix",
        "suffix",
        "gapped_edge",
        "fuzzy_full",
        "fuzzy_prefix",
        "fuzzy_suffix",
    ]
    assert [parse_line_candidate_mode(mode) for mode in valid_modes] == valid_modes

    for fuzzy_mode in ("fuzzy_full", "fuzzy_prefix", "fuzzy_suffix"):
        match_kind = line_match_kind_from_candidate_mode(fuzzy_mode)
        assert match_kind.match_mode == "inferred"
        assert match_kind.inference_reason == "fuzzy_anchor"
        assert match_kind.is_inferred is True

    assert (
        line_match_kind_from_candidate_mode("gapped_edge").inference_reason
        == "gapped_edge"
    )
    assert (
        line_match_kind_from_region_source_mode("interpolated").inference_reason
        == "anchor_interpolation"
    )

    with pytest.raises(ValueError, match="bad-mode"):
        parse_line_candidate_mode("bad-mode")

    with pytest.raises(ValueError, match="bogus"):
        line_match_kind_from_candidate_mode("bogus")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="interpolated"):
        line_match_kind_from_candidate_mode("interpolated")  # type: ignore[arg-type]


def test_line_resolution_reuses_aligned_pdf_region_without_ocr_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "Aligned PDF geometry constrains the matching line."
    line_index = _build_pdf(["Unrelated line", text])
    target_line = line_index.lines[1]
    resolver = LayoutRegionResolver(
        document_markdown=text,
        bbox_index=None,
        pdf_line_index=line_index,
    )
    aligned_region: PdfRegion = {
        "page_index": target_line.page_index,
        "bbox_2d": target_line.bbox_2d.to_list(),
        "coordinate_space": "pdf_page",
    }
    monkeypatch.setattr(
        resolver,
        "_aligned_regions_for_span",
        lambda _start, _end: ((aligned_region,), ()),
    )
    monkeypatch.setattr(
        resolver,
        "_pdf_regions_from_fragments",
        lambda *_args, **_kwargs: pytest.fail(
            "aligned PDF evidence must bypass OCR-region fallback"
        ),
    )

    regions = resolver.line_regions_for_span(
        0,
        len(text),
        fallback_text=text,
    )

    assert [region["global_line_index"] for region in regions] == [
        target_line.global_line_index
    ]


@pytest.mark.parametrize(
    (
        "expected_mode",
        "line_text",
        "markdown",
        "spatial_score",
        "include_gapped_edge",
    ),
    [
        pytest.param(
            "full",
            "alpha beta gamma delta epsilon zeta eta theta iota kappa",
            "alpha beta gamma delta epsilon zeta eta theta iota kappa",
            20.0,
            False,
            id="full",
        ),
        pytest.param(
            "compact_full",
            "alphabetagammadeltaepsilonzetaetatheta",
            "alpha beta gamma delta epsilon zeta eta theta",
            1.0,
            False,
            id="compact-full",
        ),
        pytest.param(
            "prefix",
            "alpha beta gamma delta epsilon zeta eta theta iota kappa",
            "alpha beta gamma",
            20.0,
            False,
            id="prefix",
        ),
        pytest.param(
            "suffix",
            "alpha beta gamma delta epsilon zeta eta theta iota kappa",
            "theta iota kappa",
            20.0,
            False,
            id="suffix",
        ),
        pytest.param(
            "gapped_edge",
            "alpha beta gamma delta epsilon zeta eta theta iota kappa",
            "alpha beta gamma delta x y eta theta iota kappa",
            20.0,
            True,
            id="gapped-edge",
        ),
        pytest.param(
            "fuzzy_full",
            "alpha beta gamma delta epsilon zeta eta theta kappa",
            "alpha beta gamma delta epsilon zeta eta theta iota",
            1.0,
            False,
            id="fuzzy-full",
        ),
        pytest.param(
            "fuzzy_prefix",
            "alpha beta gamma delta epsilon zeta eta theta iota kappa",
            "alpha beta xelta",
            1.0,
            False,
            id="fuzzy-prefix",
        ),
        pytest.param(
            "fuzzy_suffix",
            "alpha beta gamma delta epsilon zeta eta theta iota kappa",
            "theta iota xappa",
            1.0,
            False,
            id="fuzzy-suffix",
        ),
    ],
)
def test_line_span_candidate_generation_keeps_complete_mode_contract(
    expected_mode: str,
    line_text: str,
    markdown: str,
    spatial_score: float,
    include_gapped_edge: bool,
) -> None:
    allowed_modes = {
        "full",
        "compact_full",
        "prefix",
        "suffix",
        "gapped_edge",
        "fuzzy_full",
        "fuzzy_prefix",
        "fuzzy_suffix",
    }
    candidate_line = CandidateLine(
        line=_pdf_line(text=line_text),
        group_index=0,
        line_index_in_group=0,
        spatial_score=spatial_score,
        geometry_relation="contained",
    )
    token_window = TokenizedText.from_text(
        markdown, normalize_geometry_match_text
    ).full_window

    candidates = line_span_candidates_for_window(
        candidate_line,
        line_offset=0,
        token_window=token_window,
        include_gapped_edge=include_gapped_edge,
    )
    modes = {candidate.mode for candidate in candidates}

    assert expected_mode in modes
    assert modes <= allowed_modes


def test_line_regions_use_bbox_prior_to_choose_local_match() -> None:
    repeated = "Repeated theorem statement"
    line_index = _build_pdf(
        [
            repeated,
            "Distractor line",
            repeated,
        ]
    )
    target_line = line_index.lines[2]
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=5,
                    content=repeated,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        line_index, target_line.bbox_2d
                    ),
                )
            ]
        ],
    )
    resolver = LayoutRegionResolver(
        document_markdown=f"{repeated}\nDistractor line\n{repeated}",
        bbox_index=bbox_index,
        pdf_line_index=line_index,
    )

    line_regions = resolver.line_regions_for_span(
        None,
        None,
        fallback_text=repeated,
        bbox_regions=resolver.regions_for_text(repeated, max_block_span=1, topk=1),
    )

    assert [region["global_line_index"] for region in line_regions] == [2]


def test_regions_for_span_uses_markdown_slice_when_fragments_do_not_overlap() -> None:
    markdown_text = "Fallback theorem statement with normalized spelling."
    ocr_text = "Fallback theorem statment with normalized spelling."
    markdown = f"Opening line.\n{markdown_text}\nClosing line."
    line_index = _build_pdf(["Opening line.", ocr_text, "Closing line."])
    target_line = line_index.lines[1]
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=6,
                    content=ocr_text,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        line_index,
                        target_line.bbox_2d,
                    ),
                )
            ]
        ],
    )
    resolver = LayoutRegionResolver(
        document_markdown=markdown,
        bbox_index=bbox_index,
        pdf_line_index=line_index,
    )

    start = markdown.index(markdown_text)
    regions = resolver.regions_for_span(
        start,
        start + len(markdown_text),
        fallback_text="",
        max_block_span=1,
        topk=1,
    )

    assert regions
    assert regions[0]["coordinate_space"] == "pdf_page"
    assert regions[0]["text_excerpt"] == ocr_text
    assert regions[0]["bbox_2d"] == pytest.approx(
        target_line.bbox_2d.to_list(),
        abs=0.5,
    )
    assert regions[0]["page_index"] == target_line.page_index


def test_combined_span_resolution_queries_fragment_index_once() -> None:
    markdown = "First theorem sentence.\nSecond theorem sentence."
    line_index = _build_pdf(markdown.splitlines())
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=7,
                    content=markdown,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        line_index,
                        _union_bbox(
                            line_index.lines[0].bbox_2d,
                            line_index.lines[1].bbox_2d,
                        ),
                    ),
                )
            ]
        ],
    )
    resolver = LayoutRegionResolver(
        document_markdown=markdown,
        bbox_index=bbox_index,
        pdf_line_index=line_index,
    )

    class CountingIndex:
        def __init__(self, delegate: object) -> None:
            self.delegate = delegate
            self.calls = 0

        def overlapping(self, start: object, end: object) -> tuple:
            self.calls += 1
            return self.delegate.overlapping(start, end)  # type: ignore[attr-defined, no-any-return]

    counting_index = CountingIndex(resolver.fragment_span_index)
    resolver.fragment_span_index = counting_index  # type: ignore[assignment]

    resolved = resolver.resolve_regions_for_span(
        0,
        len(markdown),
        fallback_text=markdown,
        max_block_span=1,
        topk=1,
    )

    assert resolved.pdf_regions
    assert resolved.line_regions
    assert counting_index.calls == 1


def test_persisted_alignment_skips_dynamic_builder_and_preserves_line_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapped_texts = [
        "A paragraph aligned to one PDF line.",
        "Formula x squared equals one.",
        "Proof. The result follows directly.",
    ]
    fallback_text = "An unmapped closing sentence uses query fallback."
    markdown = "\n".join([*mapped_texts, fallback_text])
    line_index = _build_pdf([*mapped_texts, fallback_text])
    target_fallback_line = line_index.lines[-1]
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=8,
                    content=fallback_text,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        line_index,
                        target_fallback_line.bbox_2d,
                    ),
                )
            ]
        ],
    )
    alignment_lines = []
    for text, line in zip(mapped_texts, line_index.lines, strict=False):
        start = markdown.index(text)
        alignment_lines.append(
            AlignmentLineReadModel(
                global_line_index=line.global_line_index,
                page_index=line.page_index,
                block_index=line.block_index,
                line_index=line.line_index,
                bbox_2d=tuple(line.bbox_2d.to_list()),
                text=line.text,
                text_excerpt=line.text,
                markdown_fragments=(
                    AlignmentFragmentReadModel(
                        text=None,
                        markdown_start=start,
                        markdown_end=start + len(text),
                        sentence_indices=(),
                    ),
                ),
                match_modes=("direct",),
            )
        )
    alignment_index = SelectionAlignmentIndex(lines=tuple(alignment_lines))

    def fail_dynamic_builder(*_args: object, **_kwargs: object) -> list:
        raise AssertionError("persisted alignment must skip the dynamic builder")

    monkeypatch.setattr(
        layout_regions_module,
        "_build_layout_document_fragment_spans",
        fail_dynamic_builder,
    )
    resolver = LayoutRegionResolver(
        document_markdown=markdown,
        bbox_index=bbox_index,
        pdf_line_index=line_index,
        alignment_index=alignment_index,
    )

    for text, line in zip(mapped_texts, line_index.lines, strict=False):
        start = markdown.index(text)
        resolved = resolver.resolve_regions_for_span(
            start,
            start + len(text),
            fallback_text=text,
            max_block_span=1,
            topk=1,
        )
        assert resolved.pdf_region_source == "alignment"
        assert resolved.pdf_regions == (
            {
                "page_index": line.page_index,
                "bbox_2d": line.bbox_2d.to_list(),
                "coordinate_space": "pdf_page",
            },
        )
        assert resolved.line_regions[0]["global_line_index"] == line.global_line_index
        assert resolved.line_regions[0]["bbox_2d"] == line.bbox_2d.to_list()

    assert bbox_index["statement_windows_by_span"] == {}
    assert bbox_index["statement_window_views"] == {}

    fallback_start = markdown.index(fallback_text)
    fallback = resolver.resolve_regions_for_span(
        fallback_start,
        fallback_start + len(fallback_text),
        fallback_text=fallback_text,
        max_block_span=1,
        topk=1,
    )

    assert fallback.pdf_region_source == "ocr_block"
    assert fallback.pdf_regions
    assert fallback.line_regions[0]["global_line_index"] == (
        target_fallback_line.global_line_index
    )
    assert set(bbox_index["statement_windows_by_span"]) == {1}
    assert bbox_index["statement_window_views"][1]


@pytest.mark.parametrize(
    ("start", "end"),
    [(-1, 2), (2, 2), (3, 2), (0, 1000), (True, 2)],
)
def test_fragment_span_lookup_rejects_invalid_document_offsets(
    start: int | bool, end: int
) -> None:
    markdown = "Short theorem."
    resolver = LayoutRegionResolver(
        document_markdown=markdown,
        bbox_index=None,
        pdf_line_index=_build_pdf([markdown]),
    )

    assert (
        resolver.resolve_regions_for_span(
            start,
            end,
            max_block_span=1,
            topk=1,
        ).pdf_regions
        == ()
    )


def test_line_matching_accepts_minimal_pdf_regions() -> None:
    text = "Theorem statement with a PDF-only fallback region"
    line_index = _build_pdf(["Opening line", text, "Closing line"])
    target_line = line_index.lines[1]
    pdf_region = {
        "page_index": target_line.page_index,
        "bbox_2d": target_line.bbox_2d.to_list(),
        "coordinate_space": "pdf_page",
    }

    line_regions = match_text_to_line_regions(
        text,
        line_index,
        bbox_regions=[pdf_region],
        topk=1,
    )

    assert [region["global_line_index"] for region in line_regions] == [
        target_line.global_line_index
    ]


def test_geometry_normalization_aligns_unicode_and_latex_tokens() -> None:
    assert normalize_geometry_match_text("α + β ≤ γ") == normalize_geometry_match_text(
        "\\alpha + \\beta <= \\gamma"
    )


def test_query_units_preserve_closing_quote_and_bracket() -> None:
    units = _split_query_units(
        '"First important result." (See Lemma 1.) Next result follows.'
    )
    assert [unit.text for unit in units] == [
        '"First important result."',
        "(See Lemma 1.)",
        "Next result follows.",
    ]


def test_query_units_keep_display_math_atomic() -> None:
    text = "Before.\n$$\nx = 1. y = 2.\n$$\nAfter."
    units = _split_query_units(text)
    assert [unit.text for unit in units] == [
        "Before.",
        "$$\nx = 1. y = 2.\n$$",
        "After.",
    ]


def test_line_regions_force_anchor_closure_for_weak_middle_line() -> None:
    query_lines = [
        "First anchor sentence.",
        "diagram gap qqqqq rrrrr sssss",
        "Last anchor sentence.",
    ]
    pdf_lines = [
        "First anchor sentence.",
        "A B",
        "Last anchor sentence.",
    ]
    line_index = _build_pdf(pdf_lines)
    first_line = line_index.lines[0]
    last_line = line_index.lines[2]

    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=8,
                    content="\n".join(query_lines),
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        line_index,
                        _union_bbox(first_line.bbox_2d, last_line.bbox_2d),
                    ),
                )
            ]
        ],
    )
    resolver = LayoutRegionResolver(
        document_markdown="\n".join(query_lines),
        bbox_index=bbox_index,
        pdf_line_index=line_index,
    )

    line_regions = resolver.line_regions_for_span(
        None,
        None,
        fallback_text="\n".join(query_lines),
        bbox_regions=resolver.regions_for_text(
            "\n".join(query_lines), max_block_span=1, topk=1
        ),
    )

    assert [region["global_line_index"] for region in line_regions] == [0, 1, 2]
    assert line_regions[0]["match_mode"] == "direct"
    assert line_regions[0]["geometry_relation"] == "contained"
    assert line_regions[1]["match_mode"] == "inferred"
    assert line_regions[1]["inference_reason"] == "anchor_closure"
    assert line_regions[1]["geometry_relation"] == "contained"
    assert line_regions[2]["match_mode"] == "direct"


def test_line_regions_do_not_expand_from_single_anchor() -> None:
    pdf_lines = [
        "Only matching line.",
        "Nearby but unrelated line.",
        "Another unrelated line.",
    ]
    line_index = _build_pdf(pdf_lines)
    first_line = line_index.lines[0]
    last_line = line_index.lines[2]

    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=9,
                    content="Only matching line.",
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        line_index,
                        _union_bbox(first_line.bbox_2d, last_line.bbox_2d),
                    ),
                )
            ]
        ],
    )
    resolver = LayoutRegionResolver(
        document_markdown="Only matching line.",
        bbox_index=bbox_index,
        pdf_line_index=line_index,
    )

    line_regions = resolver.line_regions_for_span(
        None,
        None,
        fallback_text="Only matching line.",
        bbox_regions=resolver.regions_for_text(
            "Only matching line.", max_block_span=1, topk=1
        ),
    )

    assert [region["global_line_index"] for region in line_regions] == [0]
    assert line_regions[0]["match_mode"] == "direct"
    assert line_regions[0]["geometry_relation"] == "contained"


def test_line_regions_for_partial_span_use_aligned_markdown_fragments() -> None:
    pdf_lines = [
        "First theorem sentence.",
        "Second theorem sentence.",
    ]
    markdown = "\n".join(pdf_lines)
    line_index = _build_pdf(pdf_lines)
    first_line = line_index.lines[0]
    second_line = line_index.lines[1]

    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=11,
                    content=markdown,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        line_index,
                        _union_bbox(first_line.bbox_2d, second_line.bbox_2d),
                    ),
                )
            ]
        ],
    )
    resolver = LayoutRegionResolver(
        document_markdown=markdown,
        bbox_index=bbox_index,
        pdf_line_index=line_index,
    )

    second_start = markdown.index("Second")
    second_end = len(markdown)
    line_regions = resolver.line_regions_for_span(
        second_start,
        second_end,
        fallback_text=markdown[second_start:second_end],
    )

    assert [region["global_line_index"] for region in line_regions] == [1]


def test_line_regions_for_weak_middle_line_use_anchor_interpolation() -> None:
    markdown_lines = [
        "First anchor sentence.",
        "diagram gap qqqqq rrrrr sssss",
        "Last anchor sentence.",
    ]
    pdf_lines = [
        "First anchor sentence.",
        "A B",
        "Last anchor sentence.",
    ]
    markdown = "\n".join(markdown_lines)
    line_index = _build_pdf(pdf_lines)
    first_line = line_index.lines[0]
    last_line = line_index.lines[2]

    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=12,
                    content=markdown,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        line_index,
                        _union_bbox(first_line.bbox_2d, last_line.bbox_2d),
                    ),
                )
            ]
        ],
    )
    resolver = LayoutRegionResolver(
        document_markdown=markdown,
        bbox_index=bbox_index,
        pdf_line_index=line_index,
    )

    middle_start = markdown.index(markdown_lines[1])
    middle_end = middle_start + len(markdown_lines[1])
    line_regions = resolver.line_regions_for_span(
        middle_start,
        middle_end,
        fallback_text=markdown_lines[1],
    )

    assert [region["global_line_index"] for region in line_regions] == [1]
    assert line_regions[0]["match_mode"] == "inferred"
    assert line_regions[0]["inference_reason"] == "anchor_interpolation"
    assert line_regions[0]["interpolation_anchor_status"] == "anchored"


def test_line_regions_allow_normalized_anchor_when_ocr_has_extra_math_tokens() -> None:
    pdf_line = "For every n the sequence converges."
    markdown = "For every $n > 0$ the sequence converges."
    line_index = _build_pdf([pdf_line])
    line = line_index.lines[0]

    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=13,
                    content=markdown,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(line_index, line.bbox_2d),
                )
            ]
        ],
    )
    resolver = LayoutRegionResolver(
        document_markdown=markdown,
        bbox_index=bbox_index,
        pdf_line_index=line_index,
    )

    line_regions = resolver.line_regions_for_span(
        0,
        len(markdown),
        fallback_text=markdown,
    )

    assert [region["global_line_index"] for region in line_regions] == [0]
    assert line_regions[0]["match_mode"] == "direct"
    assert line_regions[0]["geometry_relation"] == "contained"


def test_fuzzy_line_span_candidate_records_fuzzy_anchor_reason() -> None:
    markdown = "For every $n > 0$ the sequence converges."
    candidate_line = CandidateLine(
        line=_pdf_line(text="For evry n the seqence converges."),
        group_index=0,
        line_index_in_group=0,
        spatial_score=1.0,
        geometry_relation="contained",
    )
    token_window = TokenizedText.from_text(
        markdown, normalize_geometry_match_text
    ).full_window

    fuzzy_candidate = next(
        candidate
        for candidate in line_span_candidates_for_window(
            candidate_line,
            line_offset=0,
            token_window=token_window,
        )
        if candidate.mode == "fuzzy_full"
        and markdown[candidate.raw_start : candidate.raw_end] == markdown
    )

    region = line_region_from_candidate(candidate_line, mode=fuzzy_candidate.mode)
    assert region["match_mode"] == "inferred"
    assert region["inference_reason"] == "fuzzy_anchor"
    assert region["text_excerpt"] == "For evry n the seqence converges."


def test_gapped_edge_candidates_are_only_added_in_second_pass_windows() -> None:
    pdf_line = "For every n the sequence converges rapidly."
    markdown = "For every $n > 0$ with $n^2 + 1 > 0$ the sequence converges rapidly."
    line_index = _build_pdf([pdf_line])
    line = line_index.lines[0]
    candidate_line = CandidateLine(
        line=line,
        group_index=0,
        line_index_in_group=0,
        spatial_score=1.0,
        geometry_relation="contained",
    )
    token_window = TokenizedText.from_text(
        markdown, normalize_geometry_match_text
    ).full_window

    first_pass_candidates = line_span_candidates_for_window(
        candidate_line,
        line_offset=0,
        token_window=token_window,
        include_gapped_edge=False,
    )
    assert all(candidate.mode != "gapped_edge" for candidate in first_pass_candidates)

    second_pass_candidates = gapped_edge_line_span_candidates(
        line=candidate_line,
        line_offset=0,
        token_window=token_window,
    )
    assert second_pass_candidates
    assert second_pass_candidates[0].mode == "gapped_edge"


def test_fragment_builder_expands_to_adjacent_same_page_blocks_when_single_block_is_weak() -> (
    None
):
    block_one = "For every $n > 0$"
    block_two = "the sequence converges rapidly."
    markdown = f"{block_one}\n{block_two}"
    pdf_line = "For every n the sequence converges rapidly."
    line_index = _build_pdf([pdf_line])
    line = line_index.lines[0]
    midpoint = (line.bbox_2d.x0 + line.bbox_2d.x1) / 2.0
    left_bbox = [line.bbox_2d.x0, line.bbox_2d.y0, midpoint, line.bbox_2d.y1]
    right_bbox = [midpoint, line.bbox_2d.y0, line.bbox_2d.x1, line.bbox_2d.y1]

    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=20,
                    content=block_one,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(line_index, left_bbox),
                ),
                _ocr_block(
                    index=21,
                    content=block_two,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(line_index, right_bbox),
                ),
            ]
        ],
    )

    fragments = build_pdf_backed_document_fragment_spans(
        markdown, bbox_index, line_index
    )

    boundary = len(block_one)
    spanning = [
        fragment
        for fragment in fragments
        if fragment.start < boundary < fragment.end
        and any(
            region.get("global_line_index") == 0 for region in fragment.line_regions
        )
    ]
    assert spanning


def test_page_fragment_builder_uses_same_expanded_window_alignment() -> None:
    block_one = "For every $n > 0$"
    block_two = "the sequence converges rapidly."
    markdown = f"{block_one}\n{block_two}"
    pdf_line = "For every n the sequence converges rapidly."
    line_index = _build_pdf([pdf_line])
    line = line_index.lines[0]
    midpoint = (line.bbox_2d.x0 + line.bbox_2d.x1) / 2.0
    left_bbox = [line.bbox_2d.x0, line.bbox_2d.y0, midpoint, line.bbox_2d.y1]
    right_bbox = [midpoint, line.bbox_2d.y0, line.bbox_2d.x1, line.bbox_2d.y1]

    bbox_index = build_selection_page_geometry_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=20,
                    content=block_one,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(line_index, left_bbox),
                ),
                _ocr_block(
                    index=21,
                    content=block_two,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(line_index, right_bbox),
                ),
            ]
        ],
        page_index=0,
    )

    fragments, next_cursor = build_pdf_backed_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=bbox_index,
        pdf_line_index=line_index,
        page_index=0,
        start_cursor=0,
    )

    boundary = len(block_one)
    spanning = [
        fragment
        for fragment in fragments
        if fragment.start < boundary < fragment.end
        and any(
            region.get("global_line_index") == 0 for region in fragment.line_regions
        )
    ]
    assert spanning
    assert next_cursor == len(markdown)


def test_fragment_builder_can_choose_a_three_block_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blocks = ["For every $n > 0$", "the sequence", "converges rapidly."]
    markdown = "\n".join(blocks)
    line_index = _build_pdf(["For every n the sequence converges rapidly."])
    line = line_index.lines[0]
    width = line.bbox_2d.x1 - line.bbox_2d.x0
    third = width / 3.0
    block_bboxes = [
        [
            line.bbox_2d.x0 + index * third,
            line.bbox_2d.y0,
            line.bbox_2d.x0 + (index + 1) * third,
            line.bbox_2d.y1,
        ]
        for index in range(3)
    ]
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=30 + index,
                    content=content,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        line_index, block_bboxes[index]
                    ),
                )
                for index, content in enumerate(blocks)
            ]
        ],
    )
    tokenized_texts: list[str] = []
    alignment_window_sizes: list[int] = []
    original_from_text = TokenizedText.from_text
    original_alignment = fragment_builder_module._align_block_line_fragments

    def tracked_from_text(
        cls: type[TokenizedText],
        text: str,
        normalizer: Callable[[str], str],
    ) -> TokenizedText:
        del cls
        tokenized_texts.append(text)
        return original_from_text(text, normalizer)

    monkeypatch.setattr(
        TokenizedText,
        "from_text",
        classmethod(tracked_from_text),
    )

    def tracked_alignment(**kwargs: Any) -> list[DocumentFragmentSpan]:
        block_spans = kwargs["block_spans"]
        assert isinstance(block_spans, list)
        alignment_window_sizes.append(len(block_spans))
        return original_alignment(**kwargs)

    monkeypatch.setattr(
        fragment_builder_module,
        "_align_block_line_fragments",
        tracked_alignment,
    )

    fragments = build_pdf_backed_document_fragment_spans(
        markdown, bbox_index, line_index
    )

    mapped = [
        fragment
        for fragment in fragments
        if any(region.get("global_line_index") == 0 for region in fragment.line_regions)
    ]
    assert len(mapped) == 1
    assert mapped[0].occurrence_core is not None
    first_boundary = len(blocks[0])
    second_boundary = first_boundary + 1 + len(blocks[1])
    assert mapped[0].occurrence_core.start < first_boundary
    assert mapped[0].occurrence_core.end > second_boundary
    assert alignment_window_sizes == [1, 2, 3]
    assert tokenized_texts == [markdown]


def test_strong_single_block_skips_retry_and_expansion_source_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown = "Strong single block alignment."
    line_index = _build_pdf([markdown])
    line = line_index.lines[0]
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=40,
                    content=markdown,
                    bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                        line_index,
                        line.bbox_2d,
                    ),
                )
            ]
        ],
    )
    tokenized_texts: list[str] = []
    original_from_text = TokenizedText.from_text

    def tracked_from_text(
        cls: type[TokenizedText],
        text: str,
        normalizer: Callable[[str], str],
    ) -> TokenizedText:
        del cls
        tokenized_texts.append(text)
        return original_from_text(text, normalizer)

    monkeypatch.setattr(
        TokenizedText,
        "from_text",
        classmethod(tracked_from_text),
    )
    monkeypatch.setattr(
        fragment_builder_module,
        "resolve_unanchored_segment",
        lambda **_kwargs: pytest.fail("resolved alignment built retry evidence"),
    )
    monkeypatch.setattr(
        fragment_builder_module._PageTokenSource,
        "build",
        classmethod(
            lambda *_args, **_kwargs: pytest.fail(
                "strong alignment prepared an expansion token source"
            )
        ),
    )

    fragments = build_pdf_backed_document_fragment_spans(
        markdown,
        bbox_index,
        line_index,
    )

    assert any(
        region.get("global_line_index") == 0
        for fragment in fragments
        for region in fragment.line_regions
    )
    assert tokenized_texts == [markdown]


def test_page_token_source_slices_later_windows_with_exact_raw_projection() -> None:
    page_text = "prefix ignored.\n$\\alpha+\\beta$; alpha-\nbeta omega."
    source_origin = 73
    tokenized = TokenizedText.from_text(page_text, normalize_geometry_match_text)
    source = fragment_builder_module._PageTokenSource(
        raw_start=source_origin,
        tokenized=tokenized,
        token_starts=tuple(token.raw_start for token in tokenized.tokens),
        token_ends=tuple(token.raw_end for token in tokenized.tokens),
    )
    local_start = page_text.index("$")
    local_end = len(page_text)

    shared = source.window_for(
        source_origin + local_start,
        source_origin + local_end,
    )
    standalone = TokenizedText.from_text(
        page_text[local_start:local_end],
        normalize_geometry_match_text,
    ).full_window

    assert shared is not None
    assert [
        (
            token.value,
            token.raw_start,
            token.raw_end,
        )
        for token in shared.source.tokens[shared.start_token : shared.end_token]
    ] == [
        (
            token.value,
            local_start + token.raw_start,
            local_start + token.raw_end,
        )
        for token in standalone.source.tokens
    ]
    shared_raw_span = shared.raw_span_for()
    standalone_raw_span = standalone.raw_span_for()
    assert shared_raw_span is not None
    assert standalone_raw_span is not None
    assert tuple(source_origin + value for value in shared_raw_span) == tuple(
        source_origin + local_start + value for value in standalone_raw_span
    )

    inside_alpha = page_text.index("alpha-") + 2
    assert (
        source.window_for(source_origin + inside_alpha, source_origin + local_end)
        is None
    )
