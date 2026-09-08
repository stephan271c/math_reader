from __future__ import annotations

from difflib import SequenceMatcher

import pytest

from doc_processing.matching.normalization import RenderedAlignmentTokens

from doc_processing.selection.raw_edge_policy import (
    apply_raw_edge_policy,
    compare_raw_to_markdown,
)


@pytest.mark.parametrize(
    ("raw_text", "candidate_text", "expected_reason"),
    [
        ("Theorem 2 holds.", "Theorem 2 holds.", "raw_fully_explained"),
        (
            "For every α >= 0, x -> y.",
            r"For every $\alpha \ge 0$, $x \to y$.",
            "raw_fully_explained",
        ),
    ],
)
def test_directional_policy_keeps_fully_explained_markdown(
    raw_text: str,
    candidate_text: str,
    expected_reason: str,
) -> None:
    result = apply_raw_edge_policy(raw_text=raw_text, result_text=candidate_text)

    assert result.text == candidate_text
    assert result.outcome_reason == expected_reason
    assert result.evidence.raw_coverage == 1.0
    assert result.evidence.candidate_excess_token_count == 0
    assert result.fell_back_to_raw is False


@pytest.mark.parametrize(
    ("raw_text", "candidate_text", "expected_prefix", "expected_suffix"),
    [
        ("raw before mapped core", "mapped core", "raw before", ""),
        ("mapped core raw after", "mapped core", "", "raw after"),
        (
            "raw before mapped core raw after",
            "mapped core",
            "raw before",
            "raw after",
        ),
        ("… mapped core …", "mapped core", "…", "…"),
    ],
)
def test_directional_policy_splices_raw_edges_from_one_correspondence(
    raw_text: str,
    candidate_text: str,
    expected_prefix: str,
    expected_suffix: str,
) -> None:
    result = apply_raw_edge_policy(raw_text=raw_text, result_text=candidate_text)

    assert result.outcome_reason == "raw_edges_spliced"
    assert result.evidence.unmatched_raw_only_at_edges is True
    assert result.evidence.raw_prefix == expected_prefix
    assert result.evidence.raw_suffix == expected_suffix
    raw_indexes = [pair.raw_token_index for pair in result.evidence.correspondences]
    candidate_indexes = [
        pair.candidate_token_index for pair in result.evidence.correspondences
    ]
    assert raw_indexes == sorted(set(raw_indexes))
    assert candidate_indexes == sorted(set(candidate_indexes))
    assert all(0 <= index < result.evidence.raw_token_count for index in raw_indexes)
    assert all(
        0 <= index < result.evidence.candidate_token_count
        for index in candidate_indexes
    )


def test_repeated_anchor_phrases_keep_non_crossing_endpoints() -> None:
    result = apply_raw_edge_policy(
        raw_text="start repeated core middle repeated core end",
        result_text="repeated core middle repeated core",
    )

    assert result.text == "start repeated core middle repeated core end"
    assert result.outcome_reason == "raw_edges_spliced"
    assert result.evidence.raw_core_span is not None
    assert result.evidence.candidate_core_span is not None
    assert result.evidence.raw_prefix == "start"
    assert result.evidence.raw_suffix == "end"


def test_missing_raw_middle_falls_back_even_when_edges_align() -> None:
    result = apply_raw_edge_policy(
        raw_text="alpha missing selected words omega",
        result_text="alpha candidate words omega",
    )

    assert result.text == "alpha missing selected words omega"
    assert result.outcome_reason == "raw_middle_missing_used_raw"
    assert result.evidence.unmatched_raw_only_at_edges is False
    assert result.fell_back_to_raw is True


def test_trusted_inpainting_does_not_reintroduce_raw_repeated_anchor_middle() -> None:
    result = apply_raw_edge_policy(
        raw_text="alpha raw OCR middle alpha beta",
        result_text="alpha beta",
        preserve_inpainted_markdown=True,
    )

    assert result.text == "alpha beta"
    assert result.outcome_reason == "inpainted_markdown_preserved"
    assert result.preserved_raw_edges is False
    assert result.fell_back_to_raw is False
    assert result.evidence.unmatched_raw_only_at_edges is True


@pytest.mark.parametrize(
    ("raw_text", "candidate_text", "expected_coverage"),
    [
        ("x = 0", "y = 0", 2 / 3),
        ("Theorem 2", "Theorem 3", 1 / 2),
    ],
)
def test_substitutions_do_not_count_as_explained_selected_content(
    raw_text: str,
    candidate_text: str,
    expected_coverage: float,
) -> None:
    result = apply_raw_edge_policy(raw_text=raw_text, result_text=candidate_text)

    assert result.text == raw_text
    assert result.outcome_reason == "raw_middle_missing_used_raw"
    assert result.evidence.raw_coverage == pytest.approx(expected_coverage)
    assert all(item.kind != "small_typo" for item in result.evidence.correspondences)


def test_one_missing_interior_token_falls_back_despite_high_raw_coverage() -> None:
    raw_text = "alpha beta IMPORTANT gamma delta"
    result = apply_raw_edge_policy(
        raw_text=raw_text,
        result_text="alpha beta gamma delta",
    )

    assert result.text == raw_text
    assert result.outcome_reason == "raw_middle_missing_used_raw"
    assert result.evidence.raw_coverage == 0.8
    assert result.evidence.unmatched_raw_only_at_edges is False


def test_candidate_excess_budget_distinguishes_plausible_and_dangerous_supersets() -> (
    None
):
    plausible = apply_raw_edge_policy(
        raw_text="every violet glim",
        result_text="every violet glim should make sure it reaches the zero shimmer error",
    )
    dangerous_candidate = "alpha beta " + "extra " * 30
    dangerous = apply_raw_edge_policy(
        raw_text="alpha beta",
        result_text=dangerous_candidate,
    )

    assert plausible.outcome_reason == "raw_fully_explained"
    assert plausible.evidence.candidate_excess_within_budget is True
    assert dangerous.text == "alpha beta"
    assert dangerous.outcome_reason == "candidate_excess_used_raw"
    assert dangerous.evidence.candidate_excess_within_budget is False


def test_partial_word_fallback_is_limited_to_selection_edges() -> None:
    evidence = compare_raw_to_markdown(
        raw_text="lpha beta gamm",
        candidate_text="alpha beta gamma",
    )

    assert evidence.raw_coverage == 1.0
    assert [item.raw_value for item in evidence.correspondences] == [
        "lpha",
        "beta",
        "gamm",
    ]


@pytest.mark.parametrize(
    ("raw_text", "candidate_text", "expected_text", "expected_reason"),
    [
        ("", "aligned", "aligned", "empty_raw_kept_aligned"),
        ("raw", "", "raw", "empty_candidate_used_raw"),
        ("…", "…", "…", "punctuation_exact_kept_aligned"),
        ("…", "---", "…", "punctuation_only_used_raw"),
    ],
)
def test_empty_and_punctuation_only_inputs_are_explicit(
    raw_text: str,
    candidate_text: str,
    expected_text: str,
    expected_reason: str,
) -> None:
    result = apply_raw_edge_policy(raw_text=raw_text, result_text=candidate_text)

    assert result.text == expected_text
    assert result.outcome_reason == expected_reason


def test_directional_policy_is_deterministic() -> None:
    results = [
        apply_raw_edge_policy(
            raw_text="start repeated phrase middle repeated phrase end",
            result_text="repeated phrase middle repeated phrase",
        )
        for _ in range(5)
    ]

    assert all(result == results[0] for result in results[1:])


def test_raw_to_markdown_exact_metrics_match_correspondences() -> None:
    evidence = compare_raw_to_markdown(
        raw_text="raw before mapped core raw after",
        candidate_text="mapped core",
    )

    assert evidence.correspondence_count == len(evidence.correspondences) == 2
    assert evidence.raw_coverage == 2 / 6
    assert evidence.candidate_excess_token_count == 0
    assert evidence.raw_core_span == (
        evidence.correspondences[0].raw_span[0],
        evidence.correspondences[-1].raw_span[1],
    )
    assert evidence.candidate_core_span == (
        evidence.correspondences[0].candidate_span[0],
        evidence.correspondences[-1].candidate_span[1],
    )


def test_runtime_policy_does_not_compute_character_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_ratio(*args: object, **kwargs: object) -> None:
        raise AssertionError("runtime selection must not compute character similarity")

    monkeypatch.setattr(SequenceMatcher, "ratio", unexpected_ratio)
    result = apply_raw_edge_policy(
        raw_text="alpha beta", result_text="alpha beta gamma"
    )
    assert result.text == "alpha beta gamma"
    assert result.outcome_reason == "raw_fully_explained"
    assert result.evidence.raw_coverage == 1.0


def test_normalized_equality_retains_original_raw_and_markdown_spans() -> None:
    raw = "… inter-\nnal α α …"
    candidate = r"internal $\alpha$ $\alpha$"
    evidence = compare_raw_to_markdown(raw_text=raw, candidate_text=candidate)
    assert [
        (pair.raw_token_index, pair.candidate_token_index, pair.kind)
        for pair in evidence.correspondences
    ] == [
        (0, 0, "exact"),
        (1, 1, "exact"),
        (2, 2, "exact"),
    ]
    assert [
        raw[pair.raw_span[0] : pair.raw_span[1]] for pair in evidence.correspondences
    ] == ["inter-\nnal", "α", "α"]
    assert [
        candidate[pair.candidate_span[0] : pair.candidate_span[1]]
        for pair in evidence.correspondences
    ] == ["internal", r"\alpha", r"\alpha"]
    assert (evidence.raw_prefix, evidence.raw_suffix) == ("…", "…")


def test_comparison_materializes_each_token_sequence_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_values = RenderedAlignmentTokens.values
    reads = []

    def values(tokens: RenderedAlignmentTokens) -> tuple[str, ...]:
        reads.append(tokens.raw_text)
        return original_values.__get__(tokens, RenderedAlignmentTokens)

    monkeypatch.setattr(RenderedAlignmentTokens, "values", property(values))
    text = "alpha beta " * 50
    evidence = compare_raw_to_markdown(raw_text=text, candidate_text=text)
    assert evidence.correspondence_count == 100
    assert reads == [text, text]
