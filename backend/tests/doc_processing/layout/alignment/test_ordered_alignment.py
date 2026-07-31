from __future__ import annotations

import pytest

from doc_processing.layout.alignment.ordered_alignment import (
    OrderedAlignmentEvidence,
    ordered_alignment_for_text,
)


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
