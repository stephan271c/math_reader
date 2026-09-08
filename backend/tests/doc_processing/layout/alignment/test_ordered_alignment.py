from __future__ import annotations

import pytest
from itertools import product

from doc_processing.layout.alignment import ordered_alignment

from doc_processing.layout.alignment.ordered_alignment import (
    OrderedAlignmentEvidence,
    ordered_alignment_for_text,
)


def _reference_character_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for index, char in enumerate(left, 1):
        current = [index]
        for other_index, other in enumerate(right, 1):
            current.append(
                min(
                    previous[other_index] + 1,
                    current[-1] + 1,
                    previous[other_index - 1] + (char != other),
                )
            )
        previous = current
    return previous[-1]


def _reference_steps(source: tuple[str, ...], candidate: tuple[str, ...]) -> tuple:
    """Small full-matrix oracle for the original weighted DP/traceback contract."""
    costs = [[0] * (len(candidate) + 1) for _ in range(len(source) + 1)]
    for i in range(len(source) + 1):
        costs[i][0] = i * 2
    for j in range(len(candidate) + 1):
        costs[0][j] = j

    def diagonal_cost(i: int, j: int) -> int:
        if source[i - 1] == candidate[j - 1]:
            return 0
        return (
            1
            if _reference_character_distance(source[i - 1], candidate[j - 1]) <= 1
            else 3
        )

    for i in range(1, len(source) + 1):
        for j in range(1, len(candidate) + 1):
            costs[i][j] = min(
                costs[i - 1][j - 1] + diagonal_cost(i, j),
                costs[i - 1][j] + 2,
                costs[i][j - 1] + 1,
            )
    i, j = len(source), len(candidate)
    steps = []
    while i or j:
        if i and j and costs[i][j] == costs[i - 1][j - 1] + diagonal_cost(i, j):
            cost = diagonal_cost(i, j)
            steps.append(
                (
                    i - 1,
                    j - 1,
                    {0: "exact", 1: "small_typo", 3: "substitution"}[cost],
                    cost,
                )
            )
            i -= 1
            j -= 1
        elif i and costs[i][j] == costs[i - 1][j] + 2:
            steps.append((i - 1, None, "deletion", 2))
            i -= 1
        else:
            steps.append((None, j - 1, "insertion", 1))
            j -= 1
    return tuple(reversed(steps))


def test_complete_alignments_and_evidence_match_bounded_reference() -> None:
    # 1,600 pairs exhaustively exercise repetitions, ties, substitutions, and
    # insertions/deletions. Character-distance semantics have a separate oracle.
    sequences = [
        tokens
        for size in range(4)
        for tokens in product(("aa", "ab", "zz"), repeat=size)
    ]
    for source, candidate in product(sequences, repeat=2):
        expected = _reference_steps(source, candidate)
        actual = ordered_alignment._align_tokens(source, candidate)
        assert (
            tuple(
                (step.source_index, step.candidate_index, step.kind, step.cost)
                for step in actual
            )
            == expected
        ), (source, candidate)
        pairs = ordered_alignment.ordered_token_pairs(source, candidate)
        assert tuple(
            (pair.source_index, pair.candidate_index, pair.kind) for pair in pairs
        ) == tuple(step[:3] for step in expected if step[2] in {"exact", "small_typo"})
        evidence = ordered_alignment.ordered_alignment_evidence(source, candidate)
        assert evidence.matched_ordered_source_tokens == sum(
            step[2] == "exact" for step in expected
        )
        assert evidence.substitutions == sum(
            step[2] == "small_typo" for step in expected
        )
        assert evidence.edit_cost == sum(step[3] for step in expected)


def test_compiled_typo_cost_matches_character_distance_reference() -> None:
    words = [
        "",
        "a",
        "aa",
        "ab",
        "ba",
        "α",
        "αβ",
        "🙂",
        "a🙂",
        "internal",
        "internl",
        "zzzzz",
    ]
    for source, candidate in product(words, repeat=2):
        assert ordered_alignment._substitution_cost(source, candidate) == (
            1 if _reference_character_distance(source, candidate) <= 1 else 3
        )


@pytest.mark.parametrize("tokens", [(), ("repeated",) * 200, ("alpha", "beta") * 100])
def test_equal_tokens_skip_all_typo_comparisons(
    monkeypatch: pytest.MonkeyPatch, tokens: tuple[str, ...]
) -> None:
    def unexpected_comparison(*args: object) -> None:
        raise AssertionError("normalized equality must bypass matrix comparisons")

    monkeypatch.setattr(ordered_alignment, "_substitution_cost", unexpected_comparison)
    pairs = ordered_alignment.ordered_token_pairs(tokens, tokens)
    assert [(pair.source_index, pair.candidate_index, pair.kind) for pair in pairs] == [
        (index, index, "exact") for index in range(len(tokens))
    ]
    assert ordered_alignment.ordered_alignment_evidence(tokens, tokens).exact


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        (r"x \in A", "x ∈ A"),
        ("inter-\nnal result", "internal result"),
        ("x² is bounded", "x^2 is bounded"),
    ],
)
def test_ordered_alignment_recognizes_rendered_equivalences(
    source: str, candidate: str
) -> None:
    evidence = ordered_alignment_for_text(source, candidate)

    assert evidence.exact
    assert evidence.evidence_class == "exact"
    assert evidence.source_coverage == 1.0


def test_ordered_alignment_tolerates_inserted_markdown_math_asymmetrically() -> None:
    evidence = ordered_alignment_for_text(
        "the map is continuous",
        r"the map $f : X \to Y$ is continuous",
    )

    assert evidence.matched_ordered_source_tokens == 4
    assert evidence.source_coverage == 1.0
    assert evidence.unexplained_candidate_tokens > 0


def test_ordered_alignment_records_edge_truncation_and_small_typo() -> None:
    truncated = ordered_alignment_for_text(
        "therefore the function is continuous everywhere",
        "the function is continuous everywhere",
        mode="prefix",
    )
    typo = ordered_alignment_for_text(
        "the function remains continuous",
        "the functon remains continuous",
    )

    assert truncated.missing_source_tokens == 1
    assert truncated.edit_cost == 2
    assert truncated.evidence_class == "bounded_edge_or_gap"
    assert typo.substitutions == 1
    assert typo.source_coverage == 1.0


def test_reversal_and_single_word_subset_are_not_perfect() -> None:
    reversal = ordered_alignment_for_text("alpha beta gamma", "gamma beta alpha")
    singleton = ordered_alignment_for_text("we prove the result", "the", mode="prefix")

    assert not reversal.exact
    assert reversal.matched_ordered_source_tokens < reversal.source_token_count
    assert singleton.source_coverage < 1.0


def test_compact_alignment_reports_boundary_and_minus_semantics() -> None:
    compact = ordered_alignment_for_text(
        "violetglimsreachzeroshimmer",
        "violet glims reach zero shimmer",
        mode="compact",
    )
    minus = ordered_alignment_for_text("x-y", "x - y", mode="compact")

    assert compact.compact_exact
    assert compact.evidence_class == "compact_exact"
    assert "compact_token_boundaries_erased" in compact.warnings
    assert minus.exact
    assert not minus.compact_exact


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_token_count": -1},
        {"matched_ordered_source_tokens": 4},
        {"candidate_token_count": 1, "substitutions": 2},
        {"mode": "unknown"},
        {"compact_equivalent": "yes"},
        {"warnings": ["not-a-tuple"]},
        {
            "source_token_count": 0,
            "candidate_token_count": 0,
            "compact_equivalent": True,
        },
    ],
)
def test_ordered_alignment_evidence_rejects_contradictory_counts(
    overrides: dict[str, object],
) -> None:
    fields: dict[str, object] = {
        "source_token_count": 3,
        "matched_ordered_source_tokens": 2,
        "candidate_token_count": 3,
        "substitutions": 1,
        "mode": "full",
        "compact_equivalent": False,
        "warnings": (),
    }
    fields.update(overrides)

    with pytest.raises(ValueError):
        OrderedAlignmentEvidence(**fields)  # type: ignore[arg-type]


def test_ordered_alignment_evidence_derives_exact_consequences() -> None:
    evidence = OrderedAlignmentEvidence(
        source_token_count=4,
        matched_ordered_source_tokens=2,
        candidate_token_count=5,
        substitutions=1,
        mode="full",
        compact_equivalent=False,
        warnings=(),
    )

    assert evidence.supported_source_tokens == 3
    assert evidence.source_coverage == 0.75
    assert evidence.missing_source_tokens == 1
    assert evidence.candidate_precision == 0.6
    assert evidence.unexplained_candidate_tokens == 2
    assert evidence.span_length_difference == 1
    assert evidence.edit_cost == 5
    assert not evidence.exact
    assert evidence.evidence_class == "ordered_approximate"
