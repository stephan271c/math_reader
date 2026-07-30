from __future__ import annotations

from dataclasses import fields
from itertools import product
import json
from pathlib import Path
import random

from doc_processing.matching.content import (
    ContentGateThresholds,
    PreparedStatementContent,
)
from doc_processing.matching.statement_alignment import (
    PINNED_DENSE_ALIGNMENT_POLICY,
    OrderedStatementRow,
    StatementAlignmentPolicy,
    _AggregateScore,
    align_ordered_statements,
)
from doc_processing.matching.statement_identity import (
    collect_statement_pair_evidence,
)


def _row(stable_id: str, index: int, text: str) -> OrderedStatementRow:
    return OrderedStatementRow(
        stable_id=stable_id,
        sequence_index=index,
        content=PreparedStatementContent.from_text(text),
    )


def _pairs(result: object) -> tuple[tuple[str, str], ...]:
    return tuple(
        (edge.source_id, edge.candidate_id)
        for edge in result.selected_edges  # type: ignore[attr-defined]
    )


def test_exact_anchors_split_only_the_three_bounded_gaps() -> None:
    sources = [
        _row("s-pre", 0, "pre alpha beta gamma delta"),
        _row("s-anchor-a", 1, "first unique exact anchor body"),
        _row("s-middle", 2, "middle alpha beta gamma delta"),
        _row("s-anchor-b", 3, "second unique exact anchor body"),
        _row("s-tail", 4, "tail alpha beta gamma delta"),
    ]
    candidates = [
        _row("c-pre", 0, "pre alpha beta gamma"),
        _row("c-anchor-a", 1, "first unique exact anchor body"),
        _row("c-middle", 2, "middle alpha beta gamma"),
        _row("c-anchor-b", 3, "second unique exact anchor body"),
        _row("c-tail", 4, "tail alpha beta gamma"),
    ]

    result = align_ordered_statements(sources, candidates)

    assert _pairs(result) == (
        ("s-pre", "c-pre"),
        ("s-anchor-a", "c-anchor-a"),
        ("s-middle", "c-middle"),
        ("s-anchor-b", "c-anchor-b"),
        ("s-tail", "c-tail"),
    )
    assert [edge.assignment_method for edge in result.selected_edges] == [
        "dense_monotonic_dp",
        "exact_anchor",
        "dense_monotonic_dp",
        "exact_anchor",
        "dense_monotonic_dp",
    ]
    assert [
        (segment.source_row_count, segment.candidate_row_count)
        for segment in result.statistics.segments
    ] == [(1, 1), (1, 1), (1, 1)]
    assert result.statistics.evaluated_pair_count == 5


def test_duplicate_exact_bodies_are_admissible_but_not_hard_anchors() -> None:
    body = "one repeated exact statement body with stable content"

    result = align_ordered_statements(
        [_row("s-0", 0, body), _row("s-1", 1, body)],
        [_row("c-0", 0, body), _row("c-1", 1, body)],
    )

    assert result.statistics.unique_exact_edge_count == 0
    assert result.statistics.anchor_count == 0
    assert _pairs(result) == (("s-0", "c-0"), ("s-1", "c-1"))
    assert {edge.assignment_method for edge in result.selected_edges} == {
        "dense_monotonic_dp"
    }


def test_crossing_unique_exact_edges_keep_deterministic_longest_subset() -> None:
    alpha = "complete alpha theorem with unique exact stable body"
    beta = "complete beta lemma with different exact stable body"
    gamma = "complete gamma corollary with another exact stable body"

    result = align_ordered_statements(
        [
            _row("s-alpha", 0, alpha),
            _row("s-beta", 1, beta),
            _row("s-gamma", 2, gamma),
        ],
        [
            _row("c-beta", 0, beta),
            _row("c-alpha", 1, alpha),
            _row("c-gamma", 2, gamma),
        ],
    )

    assert _pairs(result) == (
        ("s-alpha", "c-alpha"),
        ("s-gamma", "c-gamma"),
    )
    assert result.order_disposition == "crossing_unique_exact_edges"
    assert result.statistics.unique_exact_edge_count == 3
    assert result.statistics.anchor_count == 2
    assert result.statistics.crossing_unique_exact_edge_count == 1
    assert {(row.side, row.stable_id, row.reason) for row in result.unlinked_rows} == {
        ("source", "s-beta", "crossing_exact_edge_excluded"),
        ("candidate", "c-beta", "crossing_exact_edge_excluded"),
    }


def test_dense_alignment_avoids_a_local_greedy_trap() -> None:
    permissive = StatementAlignmentPolicy(
        policy_id="test-overlap-admission-v1",
        admission_gates=(ContentGateThresholds(1, 0.0, 0.0, 0.0),),
    )
    sources = [
        _row("s-0", 0, "alpha beta gamma"),
        _row("s-1", 1, "beta gamma delta"),
    ]
    candidates = [
        _row("c-0", 0, "alpha"),
        _row("c-1", 1, "beta gamma delta extra"),
    ]

    result = align_ordered_statements(sources, candidates, policy=permissive)

    assert _pairs(result) == (("s-0", "c-0"), ("s-1", "c-1"))


def test_missing_and_duplicated_rows_use_skips_without_candidate_reuse() -> None:
    repeated = "repeated alpha beta gamma delta epsilon statement"
    unique = "unique omega sigma kappa lambda theorem statement"
    result = align_ordered_statements(
        [
            _row("s-repeat-a", 0, repeated),
            _row("s-missing", 1, "unrepresented source body"),
            _row("s-repeat-b", 2, repeated),
            _row("s-unique", 3, unique),
        ],
        [_row("c-repeat", 0, repeated), _row("c-unique", 1, unique)],
    )

    pairs = _pairs(result)
    assert len({candidate for _, candidate in pairs}) == len(pairs)
    assert ("s-unique", "c-unique") in pairs
    assert sum(candidate == "c-repeat" for _, candidate in pairs) == 1
    reasons = {row.stable_id: row.reason for row in result.unlinked_rows}
    assert reasons["s-missing"] == "no_admissible_pair"
    assert "duplicate_exact_key_ambiguous" in reasons.values()


def test_explicit_sequence_indices_make_input_permutations_byte_stable() -> None:
    sources = [
        _row("source-z", 1, "second beta statement has enough stable tokens"),
        _row("source-a", 0, "first alpha statement has enough stable tokens"),
    ]
    candidates = [
        _row("candidate-z", 1, "second beta statement has enough stable tokens"),
        _row("candidate-a", 0, "first alpha statement has enough stable tokens"),
    ]

    forward = align_ordered_statements(sources, candidates)
    reversed_input = align_ordered_statements(
        list(reversed(sources)), list(reversed(candidates))
    )

    assert forward == reversed_input
    assert forward.digest == reversed_input.digest
    assert json.dumps(forward.to_payload(), sort_keys=True) == json.dumps(
        reversed_input.to_payload(), sort_keys=True
    )


def test_equal_objective_uses_stable_edge_identity_not_sequence_proximity() -> None:
    body = "alpha beta gamma delta epsilon duplicated candidate body"

    result = align_ordered_statements(
        [_row("source", 0, body)],
        [_row("stable-z", 0, body), _row("stable-a", 1, body)],
    )

    assert _pairs(result) == (("source", "stable-a"),)


def _exhaustive_pairs(
    sources: list[OrderedStatementRow],
    candidates: list[OrderedStatementRow],
    policy: StatementAlignmentPolicy,
) -> tuple[tuple[str, str], ...]:
    evidence = {
        (source_index, candidate_index): collect_statement_pair_evidence(
            source.content, candidate.content
        )
        for source_index, source in enumerate(sources)
        for candidate_index, candidate in enumerate(candidates)
    }
    best_objective: tuple[int | float, ...] | None = None
    best_ids: tuple[str, ...] | None = None
    best_pairs: tuple[tuple[str, str], ...] = ()
    for choices in product(range(-1, len(candidates)), repeat=len(sources)):
        selected_indices = [candidate for candidate in choices if candidate >= 0]
        if selected_indices != sorted(set(selected_indices)):
            continue
        if any(
            candidate >= 0 and not policy.admits(evidence[(source, candidate)])
            for source, candidate in enumerate(choices)
        ):
            continue
        selected_evidence = [
            evidence[(source, candidate)]
            for source, candidate in enumerate(choices)
            if candidate >= 0
        ]
        objective: tuple[int | float, ...] = (
            len(selected_evidence),
            sum(item.exact_safe_equal for item in selected_evidence),
            sum(item.source_recall for item in selected_evidence),
            sum(item.candidate_precision for item in selected_evidence),
            sum(item.ordered_similarity for item in selected_evidence),
            sum(item.multiset_overlap_count for item in selected_evidence),
        )
        pairs = tuple(
            (sources[source].stable_id, candidates[candidate].stable_id)
            for source, candidate in enumerate(choices)
            if candidate >= 0
        )
        ids = tuple(f"{source}|{candidate}" for source, candidate in pairs)
        if (
            best_objective is None
            or objective > best_objective
            or (objective == best_objective and ids < best_ids)
        ):
            best_objective = objective
            best_ids = ids
            best_pairs = pairs
    return best_pairs


def test_compact_dp_matches_generated_small_exhaustive_cases() -> None:
    policy = StatementAlignmentPolicy(
        policy_id="generated-overlap-admission-v1",
        admission_gates=(ContentGateThresholds(1, 0.0, 0.0, 0.0),),
    )
    generator = random.Random(1542)
    vocabulary = ("alpha", "beta", "gamma", "delta", "omega")
    for case_index in range(40):
        sources = [
            _row(
                f"s-{case_index}-{index}",
                index,
                " ".join(generator.choices(vocabulary, k=3)) + f" source{index}",
            )
            for index in range(3)
        ]
        candidates = [
            _row(
                f"c-{case_index}-{index}",
                index,
                " ".join(generator.choices(vocabulary, k=3)) + f" candidate{index}",
            )
            for index in range(3)
        ]

        result = align_ordered_statements(sources, candidates, policy=policy)

        assert _pairs(result) == _exhaustive_pairs(sources, candidates, policy)


def test_dp_state_contains_only_aggregate_scalars_and_a_first_edge_rank() -> None:
    field_names = {field.name for field in fields(_AggregateScore)}

    assert field_names == {
        "pair_count",
        "exact_safe_count",
        "source_recall_sum",
        "candidate_precision_sum",
        "ordered_similarity_sum",
        "overlap_count_sum",
        "first_edge_rank",
    }
    assert all("pair" not in name or name == "pair_count" for name in field_names)


def test_policy_and_result_payloads_are_versioned_and_research_neutral() -> None:
    body = "alpha beta gamma delta epsilon exact statement"
    result = align_ordered_statements(
        [_row("source", 0, body)], [_row("candidate", 0, body)]
    )
    serialized = json.dumps(result.to_payload(), sort_keys=True)

    assert result.policy_digest == PINNED_DENSE_ALIGNMENT_POLICY.digest
    assert "anchored-monotonic-dense-v1" in serialized
    for forbidden in (
        "confirmed",
        "retained",
        "review",
        "tier",
        "precision_recall",
    ):
        assert forbidden not in serialized


def test_frozen_order_fixture_never_silently_claims_monotonic_input() -> None:
    fixture_path = (
        Path(__file__).parents[2]
        / "fixtures"
        / "statement_alignment"
        / "order_contract_cases.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    bodies = fixture["bodies"]

    for case in fixture["cases"]:
        sources = [
            _row(f"source-{key}", index, bodies[key])
            for index, key in enumerate(case["source_order"])
        ]
        candidates = [
            _row(f"candidate-{key}", index, bodies[key])
            for index, key in enumerate(case["candidate_order"])
        ]

        result = align_ordered_statements(sources, candidates)

        assert result.order_disposition == case["expected_order_disposition"]
