"""Layout alignment scenario tests.

Scenario map:
- candidate mode contracts for exact/prefix/suffix, compact, gapped-edge, and
  fuzzy anchors;
- monotonic guard behavior through ordered block-window alignment;
- bounded anchor interpolation as separate inferred line-region behavior.
"""

from __future__ import annotations

import math

import pymupdf
import pytest

from doc_processing.layout.fragment_interpolation import line_region_from_candidate
from doc_processing.layout.fragment_span_builder import (
    build_document_fragment_spans,
    build_page_fragment_spans,
)
from doc_processing.layout.bbox_index import (
    GlmOcrTextBlock,
    build_document_statement_bbox_index,
)
from doc_processing.layout.line_span_candidates import (
    gapped_edge_line_span_candidates,
    line_span_candidates_for_window,
)
from doc_processing.layout.line_match_modes import (
    line_match_kind_from_candidate_mode,
    line_match_kind_from_region_source_mode,
    parse_line_candidate_mode,
)
from doc_processing.layout.layout_region_types import (
    CandidateLine,
)
from doc_processing.layout.layout_regions import (
    LayoutRegionResolver,
    _split_query_units,
)
from doc_processing.layout.pdf_line_index import (
    PdfLine,
    build_pdf_line_index,
    normalize_geometry_match_text,
)
from doc_processing.matching.tokens import normalize_tokens_with_spans, token_values


def _union_bbox(*bboxes: list[float] | None) -> list[float]:
    filtered = [bbox for bbox in bboxes if bbox is not None]
    assert filtered
    return [
        min(bbox[0] for bbox in filtered),
        min(bbox[1] for bbox in filtered),
        max(bbox[2] for bbox in filtered),
        max(bbox[3] for bbox in filtered),
    ]


def _glm_bbox_from_pdf_bbox(bbox: list[float]) -> list[int]:
    return [
        math.floor(bbox[0]),
        math.floor(bbox[1]),
        math.ceil(bbox[2]),
        math.ceil(bbox[3]),
    ]


def _bbox_as_ocr_1000_units(line_index: dict, line_position: int) -> list[int]:
    page = line_index["pages"][0]
    bbox = line_index["lines"][line_position]["bbox_2d"]
    return [
        math.floor(bbox[0] / page["width"] * 1000.0),
        math.floor(bbox[1] / page["height"] * 1000.0),
        math.ceil(bbox[2] / page["width"] * 1000.0),
        math.ceil(bbox[3] / page["height"] * 1000.0),
    ]


def _ocr_block(
    *,
    index: int,
    content: str,
    bbox_2d: list[float],
    native_label: str = "paragraph",
) -> GlmOcrTextBlock:
    bbox = _glm_bbox_from_pdf_bbox(bbox_2d)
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


def _build_pdf(lines: list[str]) -> dict:
    document = pymupdf.open()
    page = document.new_page(width=360, height=400)
    y = 72.0
    for line in lines:
        page.insert_text((48, y), line, fontsize=12)
        y += 18.0
    pdf_bytes = document.tobytes()
    document.close()

    line_index = build_pdf_line_index(pdf_bytes)
    assert line_index is not None
    return line_index


def test_candidate_line_matches_markdown_using_normalized_pdf_text() -> None:
    raw_text = "α-\nBeta ≤ gamma"
    markdown = "\\alpha Beta <= \\gamma"
    candidate_line = CandidateLine(
        line={
            "page_index": 0,
            "block_index": 0,
            "line_index": 0,
            "global_line_index": 0,
            "text": raw_text,
        },
        group_index=0,
        line_index_in_group=0,
        spatial_score=1.0,
        geometry_relation="contained",
    )
    block_tokens = normalize_tokens_with_spans(markdown, normalize_geometry_match_text)
    block_values = token_values(block_tokens)

    candidates = line_span_candidates_for_window(
        candidate_line,
        line_offset=0,
        block_tokens=block_tokens,
        block_values=block_values,
        start_token=0,
        end_token=len(block_tokens),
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


def test_line_span_candidate_generation_keeps_complete_mode_contract() -> None:
    expected_modes = {
        "full",
        "compact_full",
        "prefix",
        "suffix",
        "gapped_edge",
        "fuzzy_full",
        "fuzzy_prefix",
        "fuzzy_suffix",
    }
    observed_modes: set[str] = set()

    def collect_modes(
        *,
        line_text: str,
        markdown: str,
        spatial_score: float = 1.0,
        include_gapped_edge: bool = False,
    ) -> None:
        candidate_line = CandidateLine(
            line={
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "global_line_index": 0,
                "text": line_text,
            },
            group_index=0,
            line_index_in_group=0,
            spatial_score=spatial_score,
            geometry_relation="contained",
        )
        block_tokens = normalize_tokens_with_spans(
            markdown, normalize_geometry_match_text
        )
        block_values = token_values(block_tokens)

        observed_modes.update(
            candidate.mode
            for candidate in line_span_candidates_for_window(
                candidate_line,
                line_offset=0,
                block_tokens=block_tokens,
                block_values=block_values,
                start_token=0,
                end_token=len(block_tokens),
                include_gapped_edge=include_gapped_edge,
            )
        )

    line_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    collect_modes(
        line_text=line_text,
        markdown=line_text,
        spatial_score=20.0,
    )
    collect_modes(
        line_text=line_text,
        markdown="alpha beta gamma delta x y eta theta iota kappa",
        spatial_score=20.0,
        include_gapped_edge=True,
    )
    collect_modes(
        line_text=line_text,
        markdown="alpha beta gamma",
    )
    collect_modes(
        line_text=line_text,
        markdown="theta iota kappa",
    )
    collect_modes(
        line_text="alphabetagammadeltaepsilonzetaetatheta",
        markdown="alpha beta gamma delta epsilon zeta eta theta",
    )

    assert observed_modes == expected_modes


def test_line_span_candidate_producer_emits_valid_fuzzy_modes() -> None:
    markdown = "alpha beta gamma delta epsilon zeta eta theta iota"
    candidate_line = CandidateLine(
        line={
            "page_index": 0,
            "block_index": 0,
            "line_index": 0,
            "global_line_index": 0,
            "text": "alpha beta gamma delta epsilon zeta eta theta kappa",
        },
        group_index=0,
        line_index_in_group=0,
        spatial_score=1.0,
        geometry_relation="contained",
    )
    block_tokens = normalize_tokens_with_spans(markdown, normalize_geometry_match_text)
    block_values = token_values(block_tokens)

    candidates = line_span_candidates_for_window(
        candidate_line,
        line_offset=0,
        block_tokens=block_tokens,
        block_values=block_values,
        start_token=0,
        end_token=len(block_tokens),
    )
    modes = {candidate.mode for candidate in candidates}

    assert "fuzzy_full" in modes
    assert modes <= {
        "full",
        "compact_full",
        "prefix",
        "suffix",
        "gapped_edge",
        "fuzzy_full",
        "fuzzy_prefix",
        "fuzzy_suffix",
    }


def test_line_regions_use_bbox_prior_to_choose_local_match() -> None:
    repeated = "Repeated theorem statement"
    line_index = _build_pdf(
        [
            repeated,
            "Distractor line",
            repeated,
        ]
    )
    target_line = line_index["lines"][2]
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [[_ocr_block(index=5, content=repeated, bbox_2d=target_line["bbox_2d"])]],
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


def test_geometry_normalization_aligns_unicode_and_latex_tokens() -> None:
    assert normalize_geometry_match_text("α + β ≤ γ") == normalize_geometry_match_text(
        "\\alpha + \\beta <= \\gamma"
    )


def test_pdf_line_round_trips_current_json_shape() -> None:
    payload = {
        "page_index": 0,
        "block_index": 1,
        "line_index": 2,
        "global_line_index": 3,
        "bbox_2d": [1, 2, 3, 4],
        "polygon": [[1, 2], [3, 2], [3, 4], [1, 4]],
        "text": "α + β ≤ γ",
        "norm": normalize_geometry_match_text("α + β ≤ γ"),
    }

    assert PdfLine.from_mapping(payload).to_dict() == {
        "page_index": 0,
        "block_index": 1,
        "line_index": 2,
        "global_line_index": 3,
        "bbox_2d": [1.0, 2.0, 3.0, 4.0],
        "polygon": [[1.0, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0]],
        "text": "α + β ≤ γ",
        "norm": normalize_geometry_match_text("α + β ≤ γ"),
    }


def test_pdf_line_defaults_norm_and_optional_geometry() -> None:
    payload = {
        "page_index": "0",
        "block_index": "1",
        "line_index": "2",
        "global_line_index": "3",
        "text": "α + β ≤ γ",
    }

    line = PdfLine.from_mapping(payload)

    assert line.to_dict() == {
        "page_index": 0,
        "block_index": 1,
        "line_index": 2,
        "global_line_index": 3,
        "bbox_2d": None,
        "polygon": None,
        "text": "α + β ≤ γ",
        "norm": normalize_geometry_match_text("α + β ≤ γ"),
    }


@pytest.mark.parametrize(
    "payload",
    [
        {
            "block_index": 1,
            "line_index": 2,
            "global_line_index": 3,
            "text": "missing page index",
        },
        {
            "page_index": "not-int",
            "block_index": 1,
            "line_index": 2,
            "global_line_index": 3,
            "text": "bad page index",
        },
        {
            "page_index": 0,
            "block_index": 1,
            "line_index": 2,
            "global_line_index": 3,
            "bbox_2d": [1, "bad", 3, 4],
            "text": "bad bbox",
        },
    ],
)
def test_pdf_line_rejects_missing_or_malformed_required_fields(payload) -> None:
    with pytest.raises((KeyError, ValueError)):
        PdfLine.from_mapping(payload)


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
    first_line = line_index["lines"][0]
    last_line = line_index["lines"][2]

    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=8,
                    content="\n".join(query_lines),
                    bbox_2d=_union_bbox(first_line["bbox_2d"], last_line["bbox_2d"]),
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
    first_line = line_index["lines"][0]
    last_line = line_index["lines"][2]

    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=9,
                    content="Only matching line.",
                    bbox_2d=_union_bbox(first_line["bbox_2d"], last_line["bbox_2d"]),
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
    first_line = line_index["lines"][0]
    second_line = line_index["lines"][1]

    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=11,
                    content=markdown,
                    bbox_2d=_union_bbox(first_line["bbox_2d"], second_line["bbox_2d"]),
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
    first_line = line_index["lines"][0]
    last_line = line_index["lines"][2]

    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(
                    index=12,
                    content=markdown,
                    bbox_2d=_union_bbox(first_line["bbox_2d"], last_line["bbox_2d"]),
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


def test_line_regions_allow_normalized_anchor_when_ocr_has_extra_math_tokens() -> None:
    pdf_line = "For every n the sequence converges."
    markdown = "For every $n > 0$ the sequence converges."
    line_index = _build_pdf([pdf_line])
    line = line_index["lines"][0]

    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [[_ocr_block(index=13, content=markdown, bbox_2d=line["bbox_2d"])]],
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
        line={
            "page_index": 0,
            "block_index": 0,
            "line_index": 0,
            "global_line_index": 0,
            "text": "For evry n the seqence converges.",
        },
        group_index=0,
        line_index_in_group=0,
        spatial_score=1.0,
        geometry_relation="contained",
    )
    block_tokens = normalize_tokens_with_spans(markdown, normalize_geometry_match_text)
    block_values = token_values(block_tokens)

    fuzzy_candidate = next(
        candidate
        for candidate in line_span_candidates_for_window(
            candidate_line,
            line_offset=0,
            block_tokens=block_tokens,
            block_values=block_values,
            start_token=0,
            end_token=len(block_tokens),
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
    line = line_index["lines"][0]
    candidate_line = CandidateLine(
        line=line,
        group_index=0,
        line_index_in_group=0,
        spatial_score=1.0,
        geometry_relation="contained",
    )
    block_tokens = normalize_tokens_with_spans(markdown, normalize_geometry_match_text)
    block_values = token_values(block_tokens)

    first_pass_candidates = line_span_candidates_for_window(
        candidate_line,
        line_offset=0,
        block_tokens=block_tokens,
        block_values=block_values,
        start_token=0,
        end_token=len(block_tokens),
        include_gapped_edge=False,
    )
    assert all(candidate.mode != "gapped_edge" for candidate in first_pass_candidates)

    second_pass_candidates = gapped_edge_line_span_candidates(
        line=candidate_line,
        line_offset=0,
        block_tokens=block_tokens,
        block_values=block_values,
        start_token=0,
        end_token=len(block_tokens),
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
    line = line_index["lines"][0]
    midpoint = (line["bbox_2d"][0] + line["bbox_2d"][2]) / 2.0
    left_bbox = [line["bbox_2d"][0], line["bbox_2d"][1], midpoint, line["bbox_2d"][3]]
    right_bbox = [midpoint, line["bbox_2d"][1], line["bbox_2d"][2], line["bbox_2d"][3]]

    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(index=20, content=block_one, bbox_2d=left_bbox),
                _ocr_block(index=21, content=block_two, bbox_2d=right_bbox),
            ]
        ],
    )

    fragments = build_document_fragment_spans(markdown, bbox_index, line_index)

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
    line = line_index["lines"][0]
    midpoint = (line["bbox_2d"][0] + line["bbox_2d"][2]) / 2.0
    left_bbox = [line["bbox_2d"][0], line["bbox_2d"][1], midpoint, line["bbox_2d"][3]]
    right_bbox = [midpoint, line["bbox_2d"][1], line["bbox_2d"][2], line["bbox_2d"][3]]

    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(index=20, content=block_one, bbox_2d=left_bbox),
                _ocr_block(index=21, content=block_two, bbox_2d=right_bbox),
            ]
        ],
    )

    fragments, next_cursor = build_page_fragment_spans(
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


def test_fragment_builder_calls_fallback_line_region_matcher_once_without_alignment() -> (
    None
):
    markdown = "Fallback theorem statement."
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [[_ocr_block(index=30, content=markdown, bbox_2d=[10.0, 20.0, 100.0, 40.0])]],
    )
    calls = []

    def matcher(content, regions):
        calls.append((content, regions))
        return [{"match_mode": "fallback", "text_excerpt": content}]

    fragments = build_document_fragment_spans(
        markdown,
        bbox_index,
        None,
        line_region_matcher=matcher,
    )

    assert len(fragments) == 1
    assert calls == [(markdown, [fragments[0].block_region])]
    assert fragments[0].line_regions == (
        {"match_mode": "fallback", "text_excerpt": markdown},
    )


def test_document_fragment_builder_scales_ocr_1000_regions_directly() -> None:
    line_index = _build_pdf(["First line.", "Second line."])
    markdown = "First line."
    canonical_bbox = _bbox_as_ocr_1000_units(line_index, 0)
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(index=0, content=markdown, bbox_2d=canonical_bbox),
                _ocr_block(
                    index=1,
                    content="Unmatched page-bottom OCR block.",
                    bbox_2d=[850, 850, 950, 900],
                ),
            ]
        ],
    )

    fragments = build_document_fragment_spans(markdown, bbox_index, line_index)

    assert fragments
    assert fragments[0].block_region["bbox_2d"] == pytest.approx(
        line_index["lines"][0]["bbox_2d"],
        abs=0.5,
    )
    assert fragments[0].line_regions
    assert fragments[0].line_regions[0]["global_line_index"] == 0
    assert fragments[0].line_regions[0]["geometry_relation"] == "contained"
    assert bbox_index["blocks"][0]["bbox_2d"] == canonical_bbox


def test_page_fragment_builder_scales_ocr_1000_regions_directly() -> None:
    line_index = _build_pdf(["First line.", "Second line."])
    markdown = "First line."
    canonical_bbox = _bbox_as_ocr_1000_units(line_index, 0)
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(index=0, content=markdown, bbox_2d=canonical_bbox),
                _ocr_block(
                    index=1,
                    content="Unmatched page-bottom OCR block.",
                    bbox_2d=[850, 850, 950, 900],
                ),
            ]
        ],
    )

    fragments, next_cursor = build_page_fragment_spans(
        document_markdown=markdown,
        bbox_index=bbox_index,
        pdf_line_index=line_index,
        page_index=0,
        start_cursor=0,
    )

    assert fragments
    assert next_cursor == len(markdown)
    assert fragments[0].block_region["bbox_2d"] == pytest.approx(
        line_index["lines"][0]["bbox_2d"],
        abs=0.5,
    )
    assert fragments[0].line_regions
    assert fragments[0].line_regions[0]["global_line_index"] == 0
    assert fragments[0].line_regions[0]["geometry_relation"] == "contained"
    assert bbox_index["blocks"][0]["bbox_2d"] == canonical_bbox


def test_layout_resolver_keeps_canonical_index_while_scaling_ocr_1000_regions() -> None:
    line_index = _build_pdf(["First line.", "Second line."])
    markdown = "First line."
    canonical_bbox = _bbox_as_ocr_1000_units(line_index, 0)
    bbox_index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _ocr_block(index=0, content=markdown, bbox_2d=canonical_bbox),
                _ocr_block(
                    index=1,
                    content="Unmatched page-bottom OCR block.",
                    bbox_2d=[850, 850, 950, 900],
                ),
            ]
        ],
    )

    resolver = LayoutRegionResolver(
        document_markdown=markdown,
        bbox_index=bbox_index,
        pdf_line_index=line_index,
    )

    assert resolver.bbox_index is bbox_index
    assert resolver.bbox_index["blocks"][0]["bbox_2d"] == canonical_bbox

    direct_line_regions = [
        line_region
        for fragment in resolver.document_fragment_spans
        for line_region in fragment.line_regions
        if line_region.get("global_line_index") == 0
    ]
    assert len(direct_line_regions) == 1
    assert direct_line_regions[0]["match_mode"] == "direct"
    assert direct_line_regions[0]["geometry_relation"] == "contained"
    assert direct_line_regions[0]["bbox_2d"] == pytest.approx(
        line_index["lines"][0]["bbox_2d"],
        abs=0.5,
    )

    regions = resolver.regions_for_span(
        0,
        len(markdown),
        fallback_text=markdown,
        max_block_span=1,
        topk=1,
    )

    assert regions
    assert regions[0]["bbox_2d"] == pytest.approx(
        line_index["lines"][0]["bbox_2d"],
        abs=0.5,
    )
    assert regions[0]["bbox_2d"] != canonical_bbox
