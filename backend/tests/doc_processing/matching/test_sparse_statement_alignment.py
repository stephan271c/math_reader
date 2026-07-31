from __future__ import annotations

from itertools import product
import json
from pathlib import Path
import random

import pytest

from doc_processing.matching import statement_alignment as alignment_module
from doc_processing.matching.benchmark_statement_alignment import (
    run_statement_alignment_benchmark,
)
from doc_processing.matching.content import (
    ContentGateThresholds,
    PreparedStatementContent,
)
from doc_processing.matching.statement_alignment import (
    DEFINITIVE_STATEMENT_ALIGNMENT_POLICY,
    STATEMENT_ALIGNMENT_ALGORITHM_VERSION,
    InputOrderContract,
    OrderedStatementRow,
    StatementAlignmentConfig,
    StatementAlignmentPolicy,
    align_statements,
)
from doc_processing.matching.statement_identity import collect_statement_pair_evidence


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


def test_unique_exact_anchors_split_trusted_gaps() -> None:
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

    result = align_statements(sources, candidates, order_contract="trusted")

    assert _pairs(result) == (
        ("s-pre", "c-pre"),
        ("s-anchor-a", "c-anchor-a"),
        ("s-middle", "c-middle"),
        ("s-anchor-b", "c-anchor-b"),
        ("s-tail", "c-tail"),
    )
    assert [edge.assignment_method for edge in result.selected_edges] == [
        "monotonic_assignment",
        "exact_anchor",
        "monotonic_assignment",
        "exact_anchor",
        "monotonic_assignment",
    ]
    assert result.statistics.anchor_count == 2
    assert result.statistics.monotonic_segment_count == 3
    assert result.order_disposition == "trusted_monotonic"


def test_duplicate_exact_bodies_are_not_hard_anchors() -> None:
    body = "one repeated exact statement body with stable content"

    result = align_statements(
        [_row("s-0", 0, body), _row("s-1", 1, body)],
        [_row("c-0", 0, body), _row("c-1", 1, body)],
        order_contract="trusted",
    )

    assert result.statistics.unique_exact_edge_count == 0
    assert result.statistics.anchor_count == 0
    assert _pairs(result) == (("s-0", "c-0"), ("s-1", "c-1"))
    assert {edge.assignment_method for edge in result.selected_edges} == {
        "monotonic_assignment"
    }


def test_monotonic_assignment_avoids_a_local_greedy_trap() -> None:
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

    result = align_statements(
        sources,
        candidates,
        order_contract="trusted",
        policy=permissive,
    )

    assert _pairs(result) == (("s-0", "c-0"), ("s-1", "c-1"))


def test_crossing_exact_edges_use_order_independent_assignment() -> None:
    alpha = "alpha unique exact theorem stable complete body"
    beta = "beta unique exact lemma another complete body"

    result = align_statements(
        [_row("s-alpha", 0, alpha), _row("s-beta", 1, beta)],
        [_row("c-beta", 0, beta), _row("c-alpha", 1, alpha)],
        order_contract="trusted",
    )

    assert set(_pairs(result)) == {
        ("s-alpha", "c-alpha"),
        ("s-beta", "c-beta"),
    }
    assert result.order_disposition == "crossing_anchors_order_independent"
    assert result.statistics.anchor_count == 0
    assert result.statistics.crossing_unique_exact_edge_count == 1
    assert {edge.assignment_method for edge in result.selected_edges} == {
        "unordered_assignment"
    }


def test_untrusted_assignment_is_one_to_one_and_permutation_stable() -> None:
    sources = [
        _row("s-alpha", 0, "alpha unique theorem stable complete body"),
        _row("s-beta", 1, "beta unique lemma stable complete body"),
    ]
    candidates = [
        _row("c-beta", 0, "beta unique lemma stable complete body extra"),
        _row("c-alpha", 1, "alpha unique theorem stable complete body extra"),
    ]

    forward = align_statements(
        sources, candidates, order_contract="untrusted", measure_memory=False
    )
    reverse = align_statements(
        list(reversed(sources)),
        list(reversed(candidates)),
        order_contract="untrusted",
        measure_memory=False,
    )

    assert forward.to_payload() == reverse.to_payload()
    assert forward.digest == reverse.digest
    assert len({edge.candidate_id for edge in forward.selected_edges}) == len(
        forward.selected_edges
    )
    assert forward.order_disposition == "untrusted_order_independent"


def test_ambiguous_and_oversized_unordered_components_abstain() -> None:
    duplicate = "duplicate alpha beta gamma exact complete body"
    ambiguous = align_statements(
        [_row("s-0", 0, duplicate), _row("s-1", 1, duplicate)],
        [_row("c-0", 0, duplicate), _row("c-1", 1, duplicate)],
        order_contract="untrusted",
    )
    oversized = align_statements(
        [_row(f"s-{index}", index, duplicate) for index in range(3)],
        [_row(f"c-{index}", index, duplicate) for index in range(3)],
        order_contract="untrusted",
        config=StatementAlignmentConfig(unordered_component_node_limit=4),
    )

    assert not ambiguous.selected_edges
    assert {row.reason for row in ambiguous.unlinked_rows} == {
        "unordered_component_ambiguous"
    }
    assert ambiguous.statistics.abstention_reasons == ("unordered_component_ambiguous",)
    assert not oversized.selected_edges
    assert {row.reason for row in oversized.unlinked_rows} == {
        "unordered_component_oversized"
    }


def test_untrusted_maximum_cardinality_reports_endpoint_competition() -> None:
    body = "alpha beta gamma delta exact complete statement"
    result = align_statements(
        [
            _row("s-exact", 0, body),
            _row("s-extra", 1, f"{body} appendix"),
        ],
        [_row("candidate", 0, body)],
        order_contract="untrusted",
    )

    assert _pairs(result) == (("s-exact", "candidate"),)
    assert [(row.side, row.stable_id, row.reason) for row in result.unlinked_rows] == [
        ("source", "s-extra", "endpoint_assigned_elsewhere")
    ]


def test_dense_component_expands_each_endpoint_adjacency_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_deque = alignment_module.deque
    expanded_endpoints: list[tuple[str, int]] = []

    class RecordingDeque(real_deque):  # type: ignore[misc]
        def popleft(self) -> tuple[str, int]:
            endpoint = super().popleft()
            expanded_endpoints.append(endpoint)
            return endpoint

    monkeypatch.setattr(alignment_module, "deque", RecordingDeque)
    duplicate = "duplicate alpha beta gamma exact complete body"
    size = 20

    result = align_statements(
        [_row(f"s-{index}", index, duplicate) for index in range(size)],
        [_row(f"c-{index}", index, duplicate) for index in range(size)],
        order_contract="untrusted",
        config=StatementAlignmentConfig(unordered_component_node_limit=12),
        measure_memory=False,
        measure_timings=False,
    )

    assert len(expanded_endpoints) == size * 2
    assert len(set(expanded_endpoints)) == size * 2
    assert {row.reason for row in result.unlinked_rows} == {
        "unordered_component_oversized"
    }
    assert result.statistics.admissible_edge_count == size * size
    assert result.statistics.largest_work_unit_pair_count == size * size


@pytest.mark.parametrize("order_contract", ["trusted", "untrusted"])
def test_disabled_diagnostics_elide_observation_only_work(
    monkeypatch: pytest.MonkeyPatch,
    order_contract: InputOrderContract,
) -> None:
    def unexpected(*_: object, **__: object) -> object:
        pytest.fail("disabled matcher diagnostics performed observation work")

    monkeypatch.setattr(alignment_module, "perf_counter", unexpected)
    monkeypatch.setattr(alignment_module, "_payload_digest", unexpected)
    monkeypatch.setattr(alignment_module, "StatementAlignmentStatistics", unexpected)
    monkeypatch.setattr(alignment_module, "StatementAlignmentObservation", unexpected)
    monkeypatch.setattr(alignment_module.tracemalloc, "is_tracing", unexpected)
    monkeypatch.setattr(alignment_module.tracemalloc, "start", unexpected)
    monkeypatch.setattr(alignment_module.tracemalloc, "stop", unexpected)
    monkeypatch.setattr(alignment_module.tracemalloc, "get_traced_memory", unexpected)
    body = "alpha beta gamma delta epsilon exact statement"

    result = align_statements(
        [_row("source", 0, body)],
        [_row("candidate", 0, body)],
        order_contract=order_contract,
        collect_diagnostics=False,
    )

    assert _pairs(result) == (("source", "candidate"),)
    assert result.observation is None


def test_enabled_observation_contains_only_bounded_aggregate_detail() -> None:
    duplicate = "duplicate alpha beta gamma exact complete body"
    result = align_statements(
        [_row(f"s-{index}", index, duplicate) for index in range(7)],
        [_row(f"c-{index}", index, duplicate) for index in range(7)],
        order_contract="untrusted",
        measure_memory=False,
        measure_timings=False,
    )

    assert result.observation is not None
    assert result.observation.to_payload() == {
        "policy_digest": DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.digest,
        "statistics": result.statistics.to_payload(),
    }
    assert result.statistics.source_row_count == 7
    assert result.statistics.candidate_row_count == 7
    assert result.statistics.retrieved_pair_count == 49
    assert result.statistics.evaluated_pair_count == 49
    assert result.statistics.admissible_edge_count == 49
    assert result.statistics.unordered_component_count == 1
    assert result.statistics.abstained_component_count == 1
    assert result.statistics.largest_work_unit_pair_count == 49
    assert result.statistics.abstention_reasons == ("unordered_component_oversized",)


def test_diagnostics_do_not_change_authoritative_decisions() -> None:
    duplicate = "duplicate alpha beta gamma exact complete body"
    sources = [_row(f"s-{index}", index, duplicate) for index in range(3)]
    candidates = [_row(f"c-{index}", index, duplicate) for index in range(3)]
    config = StatementAlignmentConfig(unordered_component_node_limit=4)

    enabled = align_statements(
        sources,
        candidates,
        order_contract="untrusted",
        config=config,
        measure_memory=False,
        measure_timings=False,
    )
    disabled = align_statements(
        sources,
        candidates,
        order_contract="untrusted",
        config=config,
        collect_diagnostics=False,
    )

    assert enabled.selected_edges == disabled.selected_edges
    assert enabled.unlinked_rows == disabled.unlinked_rows
    assert enabled.order_disposition == disabled.order_disposition
    assert enabled.policy_id == disabled.policy_id
    assert enabled.algorithm_version == disabled.algorithm_version
    assert enabled.observation is not None
    assert disabled.observation is None


def test_disconnected_singletons_report_one_pair_as_largest_work_unit() -> None:
    rows = [
        _row(
            f"row-{index}",
            index,
            f"unique{index} alpha{index} beta{index} gamma{index} theorem",
        )
        for index in range(25)
    ]

    result = align_statements(rows, rows, order_contract="untrusted")

    assert result.statistics.unordered_component_count == len(rows)
    assert result.statistics.largest_work_unit_pair_count == 1


def test_retrieved_but_rejected_pairs_are_no_admissible_pair() -> None:
    source_text = (
        "axiomatic bounded compact operator preserves canonical measurable structure"
    )
    reordered = (
        "structure measurable canonical preserves operator compact bounded axiomatic"
    )
    candidates = [_row(f"candidate-{index}", index, reordered) for index in range(65)]

    result = align_statements(
        [_row("source", 0, source_text)],
        candidates,
        order_contract="trusted",
    )

    source_unlinked = next(
        row
        for row in result.unlinked_rows
        if row.side == "source" and row.stable_id == "source"
    )
    assert source_unlinked.reason == "no_admissible_pair"
    assert result.statistics.retrieved_pair_count == 65
    assert result.statistics.admissible_edge_count == 0
    assert result.statistics.evaluated_pair_count == 65


def _exhaustive_monotonic_pairs(
    sources: list[OrderedStatementRow],
    candidates: list[OrderedStatementRow],
    policy: StatementAlignmentPolicy,
) -> tuple[tuple[str, str], ...]:
    evidence = {
        (source, candidate): collect_statement_pair_evidence(
            sources[source].content, candidates[candidate].content
        )
        for source in range(len(sources))
        for candidate in range(len(candidates))
    }
    best_objective: tuple[int | float, ...] | None = None
    best_ids: tuple[str, ...] | None = None
    best_pairs: tuple[tuple[str, str], ...] = ()
    for choices in product(range(-1, len(candidates)), repeat=len(sources)):
        selected = [candidate for candidate in choices if candidate >= 0]
        if selected != sorted(set(selected)):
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


def test_generated_small_cases_match_test_only_exhaustive_reference() -> None:
    policy = StatementAlignmentPolicy(
        policy_id="generated-overlap-admission-v1",
        admission_gates=(ContentGateThresholds(1, 0.0, 0.0, 0.0),),
    )
    generator = random.Random(1548)
    vocabulary = ("alpha", "beta", "gamma", "delta")
    for case in range(25):
        sources = [
            _row(
                f"s-{case}-{index}",
                index,
                " ".join(generator.choices(vocabulary, k=3)) + f" source{index}",
            )
            for index in range(3)
        ]
        candidates = [
            _row(
                f"c-{case}-{index}",
                index,
                " ".join(generator.choices(vocabulary, k=3)) + f" candidate{index}",
            )
            for index in range(3)
        ]

        result = align_statements(
            sources,
            candidates,
            order_contract="trusted",
            policy=policy,
        )

        assert _pairs(result) == _exhaustive_monotonic_pairs(
            sources, candidates, policy
        )


def test_inverted_index_overlap_is_reused_for_admission_and_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _row("source", 0, "alpha beta gamma delta theorem conclusion")
    candidate = _row(
        "candidate", 0, "alpha beta gamma delta theorem conclusion appendix"
    )

    def fail_recomputation(*args: object, **kwargs: object) -> int:
        raise AssertionError("multiset overlap was recomputed")

    monkeypatch.setattr(
        "doc_processing.matching.statement_alignment.multiset_overlap_count",
        fail_recomputation,
    )

    result = align_statements(
        [source], [candidate], order_contract="trusted", measure_memory=False
    )

    assert _pairs(result) == (("source", "candidate"),)


def test_payload_is_versioned_neutral_and_measurement_independent() -> None:
    body = "alpha beta gamma delta epsilon exact statement"
    first = align_statements(
        [_row("source", 0, body)],
        [_row("candidate", 0, body)],
        order_contract="trusted",
        measure_memory=False,
    )
    second = align_statements(
        [_row("source", 0, body)],
        [_row("candidate", 0, body)],
        order_contract="trusted",
        measure_memory=True,
    )

    serialized = json.dumps(first.to_payload(), sort_keys=True)
    assert first.policy_id == DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.policy_id
    assert first.policy_digest == DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.digest
    assert STATEMENT_ALIGNMENT_ALGORITHM_VERSION in serialized
    assert first.to_payload() == second.to_payload()
    assert first.digest == second.digest
    assert "dense" not in serialized


def test_matching_source_has_no_retired_engine_symbols() -> None:
    matching = Path(__file__).parents[3] / "doc_processing" / "matching"
    python_source = "\n".join(
        path.read_text(encoding="utf-8") for path in matching.glob("*.py")
    )
    for retired in (
        "align_" + "ordered_statements",
        "PINNED_" + "DENSE_ALIGNMENT_POLICY",
        "dense_" + "fallback_pair_limit",
        "_align_" + "dense_segment",
    ):
        assert retired not in python_source


def test_benchmark_is_matcher_only_and_reports_structural_workload() -> None:
    report = run_statement_alignment_benchmark(8, 11)

    assert report["workload"] == {
        "kind": "sparse-large-paper",
        "source_row_count": 8,
        "candidate_row_count": 11,
        "requested_pair_count": 88,
    }
    assert report["measurement"]["scope"] == "matcher_only"  # type: ignore[index]
    assert report["result"]["largest_work_unit_pair_count"] == 88  # type: ignore[index]
    assert report["result"]["evaluated_pair_count"] == 0  # type: ignore[index]
