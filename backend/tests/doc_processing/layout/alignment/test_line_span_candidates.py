from __future__ import annotations

from typing import Any

import pytest

import doc_processing.layout.alignment.fragment_interpolation as interpolation_module
import doc_processing.layout.alignment.line_span_candidates as candidates_module
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.alignment.fragment_interpolation import (
    resolve_unanchored_segment,
)
from doc_processing.layout.layout_region_types import CandidateLine, LineSpanCandidate
from doc_processing.layout.alignment.line_span_candidates import (
    gapped_edge_line_span_candidates,
    line_span_candidates_for_lines,
    line_span_candidates_for_window,
)
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLine,
    normalize_geometry_match_text,
)
from doc_processing.matching.tokens import TokenWindow, TokenizedText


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


def _candidate_line(text: str, *, line_index: int = 0) -> CandidateLine:
    return CandidateLine(
        line=_pdf_line(
            text=text,
            line_index=line_index,
            global_line_index=line_index,
        ),
        group_index=0,
        line_index_in_group=line_index,
        spatial_score=1.0,
        geometry_relation="line_region",
    )


def _signatures(
    candidates: list[LineSpanCandidate],
) -> list[tuple[int, int, int, int, float, str]]:
    return [
        (
            candidate.token_start,
            candidate.token_end,
            candidate.raw_start,
            candidate.raw_end,
            candidate.score,
            candidate.mode,
        )
        for candidate in candidates
    ]


def test_primary_alignment_finds_compact_pdf_line_span() -> None:
    # Project-owned synthetic prose shaped like space-damaged PDF extraction.
    md = (
        "... every violet glim should make sure it reaches the zero shimmer error. "
        "While more polishing is usually needed"
    )
    token_window = TokenizedText.from_text(
        md, normalize_geometry_match_text
    ).full_window
    line = CandidateLine(
        line=_pdf_line(
            text=". . .everyvioletglimshouldmakesureitreachesthezeroshimmererror.Whilemore",
            bbox_2d=[0, 0, 100, 20],
        ),
        group_index=0,
        line_index_in_group=0,
        spatial_score=1.0,
        geometry_relation="line_region",
    )

    candidates = line_span_candidates_for_window(
        line,
        line_offset=0,
        token_window=token_window,
    )
    compact = next(
        candidate for candidate in candidates if candidate.mode == "compact_full"
    )

    assert {candidate.mode for candidate in candidates} <= {
        "full",
        "compact_full",
        "prefix",
        "suffix",
        "gapped_edge",
        "fuzzy_full",
        "fuzzy_prefix",
        "fuzzy_suffix",
    }
    assert md[compact.raw_start : compact.raw_end].startswith(
        "every violet glim should make sure it reaches the zero shimmer error. While more"
    )


def test_fuzzy_variant_signatures_preserve_lengths_modes_and_raw_offsets() -> None:
    markdown = "alpha beta changed delta epsilon"
    token_window = TokenizedText.from_text(
        markdown, normalize_geometry_match_text
    ).full_window

    candidates = line_span_candidates_for_window(
        _candidate_line("alpha beta gamma delta epsilon"),
        line_offset=0,
        token_window=token_window,
    )

    assert _signatures(candidates) == [
        (0, 5, 0, 32, 112.4889, "fuzzy_full"),
        (1, 5, 6, 32, 109.8273, "fuzzy_full"),
        (0, 4, 0, 24, 109.3217, "fuzzy_full"),
        (2, 5, 11, 32, 107.7206, "fuzzy_full"),
        (0, 2, 0, 10, 99.0, "fuzzy_prefix"),
        (3, 5, 19, 32, 99.0, "fuzzy_suffix"),
        (0, 1, 0, 5, 98.0, "fuzzy_prefix"),
        (1, 2, 6, 10, 98.0, "fuzzy_prefix"),
    ]


def test_latex_and_punctuation_keep_exact_raw_character_bounds() -> None:
    markdown = r"Before $\alpha+\beta$; after."
    token_window = TokenizedText.from_text(
        markdown, normalize_geometry_match_text
    ).full_window

    candidates = line_span_candidates_for_window(
        _candidate_line(r"$\alpha+\beta$;"),
        line_offset=0,
        token_window=token_window,
    )

    assert _signatures(candidates)[0] == (1, 3, 7, 22, 126.0, "full")
    assert (
        markdown[candidates[0].raw_start : candidates[0].raw_end] == r"$\alpha+\beta$;"
    )


def test_repeated_equal_score_occurrences_prune_to_the_first_eight() -> None:
    markdown = " ".join(["alpha beta gamma delta"] * 12)
    token_window = TokenizedText.from_text(
        markdown, normalize_geometry_match_text
    ).full_window

    candidates = line_span_candidates_for_window(
        _candidate_line("alpha beta gamma delta"),
        line_offset=0,
        token_window=token_window,
    )

    assert _signatures(candidates) == [
        (0, 4, 0, 22, 126.0, "full"),
        (4, 8, 23, 45, 126.0, "full"),
        (8, 12, 46, 68, 126.0, "full"),
        (12, 16, 69, 91, 126.0, "full"),
        (16, 20, 92, 114, 126.0, "full"),
        (20, 24, 115, 137, 126.0, "full"),
        (24, 28, 138, 160, 126.0, "full"),
        (28, 32, 161, 183, 126.0, "full"),
    ]


def test_ordinary_path_keeps_each_variant_and_final_population_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown = " ".join(["alpha beta gamma delta"] * 250)
    token_window = TokenizedText.from_text(
        markdown, normalize_geometry_match_text
    ).full_window
    variant_counts: list[int] = []
    retained_counts: list[int] = []
    original = candidates_module._variant_span_candidates
    original_upsert = candidates_module._upsert_bounded_line_span_candidate

    def tracked_variant_candidates(**kwargs: Any) -> list[LineSpanCandidate]:
        candidates = original(**kwargs)
        variant_counts.append(len(candidates))
        return candidates

    monkeypatch.setattr(
        candidates_module, "_variant_span_candidates", tracked_variant_candidates
    )

    def tracked_upsert(
        by_span: dict[tuple[int, int], LineSpanCandidate],
        candidate: LineSpanCandidate,
    ) -> None:
        original_upsert(by_span, candidate)
        retained_counts.append(len(by_span))

    monkeypatch.setattr(
        candidates_module,
        "_upsert_bounded_line_span_candidate",
        tracked_upsert,
    )

    candidates = line_span_candidates_for_window(
        _candidate_line("alpha beta gamma delta"),
        line_offset=0,
        token_window=token_window,
    )

    assert variant_counts
    assert max(variant_counts) <= 8
    assert retained_counts
    assert max(retained_counts) <= 8
    assert len(candidates) == 8


def test_gapped_edge_builds_each_prefix_and_suffix_variant_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown = "a0 a1 a2 a3 a4 a5 noise1 noise2 a7 a8 a9 a10 a11 a12"
    token_window = TokenizedText.from_text(
        markdown, normalize_geometry_match_text
    ).full_window
    calls: list[tuple[str, int]] = []
    original = candidates_module._variant_span_candidates

    def tracked_variant_candidates(**kwargs: Any) -> list[LineSpanCandidate]:
        mode = kwargs["mode"]
        variant_tokens = kwargs["variant_tokens"]
        assert isinstance(mode, str)
        assert isinstance(variant_tokens, list)
        calls.append((mode, len(variant_tokens)))
        return original(**kwargs)

    monkeypatch.setattr(
        candidates_module, "_variant_span_candidates", tracked_variant_candidates
    )

    candidates = gapped_edge_line_span_candidates(
        line=_candidate_line("a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12"),
        line_offset=0,
        token_window=token_window,
    )

    assert calls == [
        ("prefix", 6),
        ("prefix", 4),
        ("prefix", 3),
        ("prefix", 2),
        ("suffix", 6),
        ("suffix", 4),
        ("suffix", 3),
        ("suffix", 2),
    ]
    assert _signatures(candidates)[0] == (
        0,
        14,
        0,
        52,
        106.1654,
        "gapped_edge",
    )


def test_compact_window_evidence_is_shared_across_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown = "alpha beta gamma delta epsilon zeta eta theta"
    token_window = TokenizedText.from_text(
        markdown, normalize_geometry_match_text
    ).full_window
    build_count = 0
    original = candidates_module._build_compact_window_evidence

    def tracked_build(window: TokenWindow) -> Any:
        nonlocal build_count
        build_count += 1
        return original(window)

    monkeypatch.setattr(
        candidates_module, "_build_compact_window_evidence", tracked_build
    )

    candidates_by_line = line_span_candidates_for_lines(
        [
            _candidate_line("alphabetagammadelta"),
            _candidate_line("epsilonzetaetatheta", line_index=1),
        ],
        line_offsets=[0, 1],
        token_window=token_window,
    )

    assert build_count == 1
    assert _signatures(candidates_by_line[0])[0] == (
        0,
        4,
        0,
        22,
        121.0,
        "compact_full",
    )
    assert _signatures(candidates_by_line[1])[0] == (
        4,
        8,
        23,
        45,
        121.0,
        "compact_full",
    )

    line_span_candidates_for_lines(
        [_candidate_line("alpha beta gamma delta")],
        line_offsets=[0],
        token_window=token_window,
    )
    assert build_count == 1


def test_narrow_retry_regenerates_beyond_the_original_top_eight() -> None:
    markdown = " ".join(["alpha beta gamma delta"] * 12)
    token_window = TokenizedText.from_text(
        markdown, normalize_geometry_match_text
    ).full_window
    lines = [_candidate_line("alpha beta gamma delta")]
    ordinary_candidates = line_span_candidates_for_lines(
        lines,
        line_offsets=[0],
        token_window=token_window,
    )

    [selected] = resolve_unanchored_segment(
        segment_indices=[0],
        lines=lines,
        ordinary_candidates_by_line=ordinary_candidates,
        token_window=token_window,
        left_boundary=32,
        right_boundary=48,
    )

    assert selected is not None
    assert _signatures([selected]) == [(32, 36, 184, 206, 126.0, "full")]


def test_equal_retry_window_reuses_ordinary_evidence_and_only_builds_gapped_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown = "a0 a1 a2 a3 a4 a5 noise1 noise2 a7 a8 a9 a10 a11 a12"
    token_window = TokenizedText.from_text(
        markdown, normalize_geometry_match_text
    ).full_window
    lines = [_candidate_line("a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12")]
    ordinary_candidates = line_span_candidates_for_lines(
        lines,
        line_offsets=[0],
        token_window=token_window,
    )
    retry_only = LineSpanCandidate(
        line_offset=0,
        token_start=0,
        token_end=token_window.end_token,
        raw_start=0,
        raw_end=len(markdown),
        score=999.0,
        mode="gapped_edge",
    )
    monkeypatch.setattr(
        interpolation_module,
        "line_span_candidates_for_lines",
        lambda *_args, **_kwargs: pytest.fail("ordinary candidates were regenerated"),
    )
    monkeypatch.setattr(
        interpolation_module,
        "gapped_edge_line_span_candidates",
        lambda **_kwargs: [retry_only],
    )

    [selected] = resolve_unanchored_segment(
        segment_indices=[0],
        lines=lines,
        ordinary_candidates_by_line=ordinary_candidates,
        token_window=token_window,
        left_boundary=token_window.start_token,
        right_boundary=token_window.end_token,
    )

    assert selected is retry_only


@pytest.mark.parametrize(
    ("markdown", "texts"),
    [
        (
            "alpha beta gamma delta epsilon zeta eta theta",
            ["alpha beta gamma delta", "epsilon zeta eta theta"],
        ),
        ("alpha beta gamma delta " * 4, ["alpha beta gamma delta"] * 3),
        (
            "heading alpha beta heading gamma delta",
            ["heading", "alpha beta", "heading", "gamma delta"],
        ),
        (
            "alpha beta gamma delta epsilon zeta eta theta",
            ["alphabetagammadelta", "epsilonzetaetatheta"],
        ),
        (
            "alpha beta gamma delta epsilon zeta eta theta",
            ["epsilon zeta eta theta", "alpha beta gamma delta"],
        ),
        (
            "alpha beta gamma delta epsilon zeta eta theta",
            ["alpha beta typo delta", "epsilon zeta"],
        ),
        (
            "alpha beta gamma delta epsilon zeta eta theta",
            ["alpha beta gamma delta extra", "extra epsilon zeta eta theta"],
        ),
        (
            "alpha beta gamma delta epsilon zeta eta theta",
            ["alpha beta", "unmatched unicorn", "epsilon zeta"],
        ),
    ],
)
def test_exact_staging_agrees_with_exhaustive_selection(markdown, texts) -> None:
    from doc_processing.layout.alignment.line_candidate_selection import (
        select_monotonic_line_candidates,
    )

    window = TokenizedText.from_text(
        markdown, normalize_geometry_match_text
    ).full_window
    lines = [
        _candidate_line(text, line_index=index) for index, text in enumerate(texts)
    ]
    exhaustive = select_monotonic_line_candidates(
        line_span_candidates_for_lines(
            lines, line_offsets=range(len(lines)), token_window=window
        )
    )
    staged = candidates_module.try_exact_line_mapping(lines, token_window=window)
    if staged is not None:
        assert staged == exhaustive
    else:
        assert any(
            item is None or item.mode.startswith("fuzzy") for item in exhaustive
        ) or texts[0].startswith("epsilon")


def test_exact_global_pass_skips_fuzzy_scores_and_retains_repeated_alternatives(
    monkeypatch,
) -> None:
    window = TokenizedText.from_text(
        "alpha beta gamma delta " * 4, normalize_geometry_match_text
    ).full_window
    lines = [
        _candidate_line("alpha beta gamma delta", line_index=index)
        for index in range(3)
    ]
    monkeypatch.setattr(
        candidates_module,
        "similarity_ratios",
        lambda *_args: pytest.fail("settled exact mapping scored fuzzily"),
    )
    selected = candidates_module.try_exact_line_mapping(lines, token_window=window)
    assert selected is not None
    assert [(item.token_start, item.token_end) for item in selected] == [
        (0, 4),
        (4, 8),
        (8, 12),
    ]


def test_locally_exact_match_cannot_skip_competing_global_fuzzy_mapping() -> None:
    from doc_processing.layout.alignment.line_candidate_selection import (
        select_monotonic_line_candidates,
    )

    window = TokenizedText.from_text(
        "alpha beta gamma delta", normalize_geometry_match_text
    ).full_window
    lines = [
        _candidate_line("alpha beta gamma delta"),
        _candidate_line("alpha beta gamma delta", line_index=1),
    ]
    assert candidates_module.try_exact_line_mapping(lines, token_window=window) is None
    selected = select_monotonic_line_candidates(
        line_span_candidates_for_lines(lines, line_offsets=[0, 1], token_window=window)
    )
    assert all(item is not None for item in selected)
    assert any(item.mode.startswith("fuzzy") for item in selected if item is not None)


def test_fuzzy_fallback_preserves_legacy_scores_without_global_cache_retention() -> (
    None
):
    from doc_processing.matching import scoring

    window = TokenizedText.from_text(
        "alpha beta changed delta epsilon", normalize_geometry_match_text
    ).full_window
    scoring._similarity_scores.cache_clear()
    line_span_candidates_for_window(
        _candidate_line("alpha beta gamma delta epsilon"),
        line_offset=0,
        token_window=window,
    )
    assert scoring._similarity_scores.cache_info().currsize == 0
    scoring.score_statements("ordinary consumer", "ordinary comparison")
    scoring.score_statements("ordinary consumer", "ordinary comparison")
    assert scoring._similarity_scores.cache_info().hits == 1


def test_fuzzy_fallback_reuses_scores_for_repeated_lines(monkeypatch) -> None:
    window = TokenizedText.from_text(
        "alpha beta gamma delta epsilon zeta eta theta",
        normalize_geometry_match_text,
    ).full_window
    calls: list[tuple[str, str]] = []
    original = candidates_module.similarity_ratios

    def score(query: str, candidate: str, include_partial: bool):
        calls.append((query, candidate))
        return original(query, candidate, include_partial)

    monkeypatch.setattr(candidates_module, "similarity_ratios", score)
    lines = [
        _candidate_line("alpha beta typo delta", line_index=index) for index in range(3)
    ]
    rows = line_span_candidates_for_lines(
        lines, line_offsets=[0, 1, 2], token_window=window
    )
    assert calls
    assert len(calls) == len(set(calls))
    assert _signatures(rows[0]) == _signatures(rows[1]) == _signatures(rows[2])
