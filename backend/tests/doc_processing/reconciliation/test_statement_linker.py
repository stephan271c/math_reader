from __future__ import annotations

import json

import pytest

from doc_processing.matching.content import PreparedStatementContent
from doc_processing.matching.statement_alignment import (
    PINNED_DENSE_ALIGNMENT_POLICY,
    OrderedStatementRow,
    StatementAlignmentPolicy,
    StatementAlignmentResult,
)
from doc_processing.reconciliation import statement_linker as linker_module
from doc_processing.reconciliation.statement_linker import (
    STATEMENT_LINKER_VERSION,
    StatementLinkDecision,
    StatementLinkLlmRow,
    StatementLinkTexRow,
    link_statements,
)


def _tex(tex_id: str, text: str) -> StatementLinkTexRow:
    return StatementLinkTexRow(tex_id, PreparedStatementContent.from_text(text))


def _llm(llm_id: str, text: str) -> StatementLinkLlmRow:
    return StatementLinkLlmRow(llm_id, PreparedStatementContent.from_text(text))


def _linked_pairs(
    decisions: tuple[StatementLinkDecision, ...],
) -> set[tuple[str, str]]:
    return {
        (decision.tex_id, decision.llm_stable_id)
        for decision in decisions
        if decision.outcome == "linked" and decision.llm_stable_id is not None
    }


def test_exact_unique_statement_links_without_a_second_match_class() -> None:
    body = "Every compact alpha space admits one finite beta cover."

    [decision] = link_statements([_tex("tex-a", body)], [_llm("part-1#0", body)])

    assert decision.outcome == "linked"
    assert decision.exact_safe is True
    assert decision.scores is not None
    assert decision.scores.ordered_similarity == 1.0
    assert decision.tie_break_id == "tex-a|part-1#0"
    assert decision.linker_version == STATEMENT_LINKER_VERSION


def test_production_adapter_invokes_the_pinned_shared_core_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = PreparedStatementContent.from_text(
        "Every compact alpha space admits one finite beta cover."
    )
    command_content = PreparedStatementContent.from_text(
        r"Every compact $\alpha$ space admits one finite $\beta$ cover."
    )
    raw_command_content = PreparedStatementContent.from_text(
        r"Every \textbf{compact} $\alpha$ space admits one finite $\beta$ cover."
    )
    calls: list[
        tuple[
            tuple[OrderedStatementRow, ...],
            tuple[OrderedStatementRow, ...],
            StatementAlignmentPolicy,
        ]
    ] = []
    real_align = linker_module.align_ordered_statements

    def observed_align(
        source_rows: tuple[OrderedStatementRow, ...],
        candidate_rows: tuple[OrderedStatementRow, ...],
        *,
        policy: StatementAlignmentPolicy,
    ) -> StatementAlignmentResult:
        calls.append((source_rows, candidate_rows, policy))
        return real_align(source_rows, candidate_rows, policy=policy)

    monkeypatch.setattr(linker_module, "align_ordered_statements", observed_align)

    [decision] = link_statements(
        [
            StatementLinkTexRow(
                "tex-a",
                content,
                command_content=command_content,
                raw_command_content=raw_command_content,
                sequence_index=5,
            )
        ],
        [StatementLinkLlmRow("part-1#0", content, sequence_index=7)],
    )

    assert decision.outcome == "linked"
    assert len(calls) == 1
    sources, candidates, policy = calls[0]
    assert policy is PINNED_DENSE_ALIGNMENT_POLICY
    assert sources[0] == OrderedStatementRow(
        "tex-a",
        5,
        content,
        command_content=command_content,
        raw_command_content=raw_command_content,
    )
    assert candidates[0] == OrderedStatementRow("part-1#0", 7, content)


@pytest.mark.parametrize(
    ("case_id", "complete", "incomplete"),
    [
        (
            "checked-prefix",
            "For every bounded sequence the selected subsequence converges under the compactness assumption",
            "bounded sequence the selected subsequence converges under the compactness assumption",
        ),
        (
            "checked-middle",
            "The induced operator preserves each measurable section over the chosen finite partition",
            "The induced operator preserves each section over the chosen finite partition",
        ),
        (
            "checked-suffix",
            "This canonical morphism is uniquely determined by the compatible local restrictions",
            "This canonical morphism is uniquely determined by the compatible local",
        ),
    ],
    ids=["missing-prefix", "missing-middle", "missing-suffix"],
)
def test_checked_incomplete_body_shapes_link_to_exact_stable_pairs(
    case_id: str,
    complete: str,
    incomplete: str,
) -> None:
    [decision] = link_statements(
        [_tex(f"tex-{case_id}", complete)],
        [_llm(f"part-reviewed.json#{case_id}", incomplete)],
    )

    assert decision.outcome == "linked"
    assert (decision.tex_id, decision.llm_stable_id) == (
        f"tex-{case_id}",
        f"part-reviewed.json#{case_id}",
    )
    assert decision.exact_safe is False
    assert decision.scores is not None
    assert decision.scores.multiset_precision == 1.0


def test_checked_incomplete_and_near_duplicate_pairs_are_permutation_stable() -> None:
    tex_rows = [
        _tex(
            "tex-prefix",
            "For every bounded sequence the selected subsequence converges under the compactness assumption",
        ),
        _tex(
            "tex-sibling-a",
            "The comparison map sends every marked vertex into the first closed component",
        ),
        _tex(
            "tex-sibling-b",
            "The comparison map sends every marked vertex into the second closed component",
        ),
    ]
    llm_rows = [
        _llm(
            "reviewed.json#0",
            "bounded sequence the selected subsequence converges under the compactness assumption",
        ),
        _llm(
            "reviewed.json#1",
            "comparison map sends every marked vertex into the first closed component",
        ),
        _llm(
            "reviewed.json#2",
            "comparison map sends every marked vertex into the second closed component",
        ),
    ]
    expected = {
        ("tex-prefix", "reviewed.json#0"),
        ("tex-sibling-a", "reviewed.json#1"),
        ("tex-sibling-b", "reviewed.json#2"),
    }

    forward = link_statements(tex_rows, llm_rows)
    permuted = link_statements(list(reversed(tex_rows)), list(reversed(llm_rows)))

    assert _linked_pairs(forward) == expected
    assert forward == permuted


def test_two_tex_rows_competing_for_one_llm_row_remain_one_to_one() -> None:
    body = "alpha beta gamma delta epsilon zeta eta theta"
    decisions = link_statements(
        [_tex("tex-a", body), _tex("tex-b", body)],
        [_llm("part-1#0", body)],
    )

    assert len(_linked_pairs(decisions)) == 1
    assert sum(decision.outcome == "unlinked" for decision in decisions) == 1
    unlinked = next(row for row in decisions if row.outcome == "unlinked")
    assert unlinked.reason == "admissible_pair_assigned_elsewhere"


def test_two_llm_rows_competing_for_one_tex_row_emit_only_one_link() -> None:
    body = "alpha beta gamma delta epsilon zeta eta theta"

    [decision] = link_statements(
        [_tex("tex-a", body)],
        [_llm("part-1#1", body), _llm("part-1#0", body)],
    )

    assert decision.outcome == "linked"
    assert decision.llm_stable_id == "part-1#0"


def test_repeated_sibling_statements_are_resolved_once_in_each_direction() -> None:
    body = "A repeated sibling statement has the same complete normalized body."
    decisions = link_statements(
        [_tex("tex-b", body), _tex("tex-a", body)],
        [_llm("part-1#1", body), _llm("part-1#0", body)],
    )

    pairs = _linked_pairs(decisions)
    assert len(pairs) == 2
    assert len({tex_id for tex_id, _ in pairs}) == 2
    assert len({llm_id for _, llm_id in pairs}) == 2


def test_tex_and_llm_input_permutations_do_not_change_stable_links() -> None:
    first = "First alpha statement has complete unique omega content."
    second = "Second beta statement has complete unique sigma content."
    tex_rows = [_tex("tex-b", second), _tex("tex-a", first)]
    llm_rows = [_llm("part-1#1", second), _llm("part-1#0", first)]

    forward = link_statements(tex_rows, llm_rows)
    permuted = link_statements(list(reversed(tex_rows)), list(reversed(llm_rows)))

    assert forward == permuted
    assert _linked_pairs(forward) == {
        ("tex-a", "part-1#0"),
        ("tex-b", "part-1#1"),
    }


def test_equal_evidence_uses_stable_llm_identity_as_the_tie_break() -> None:
    body = "alpha beta gamma delta epsilon zeta eta theta"
    rows = [_llm("stable-z", body), _llm("stable-a", body)]

    [forward] = link_statements([_tex("tex-a", body)], rows)
    [reverse] = link_statements([_tex("tex-a", body)], list(reversed(rows)))

    assert forward == reverse
    assert forward.llm_stable_id == "stable-a"
    assert forward.tie_break_id == "tex-a|stable-a"


def test_command_conflict_is_retained_as_evidence_but_does_not_gate_identity() -> None:
    tex = _tex(
        "tex-a",
        r"Assume alpha beta and $x \in A$ then gamma delta epsilon follows.",
    )
    llm = _llm(
        "part-1#0",
        r"Assume alpha beta and $x \notin A$ then gamma delta epsilon follows.",
    )

    [decision] = link_statements([tex], [llm])

    assert decision.outcome == "linked"
    assert decision.command_evidence is not None
    assert decision.command_evidence.conflicting is True
    assert decision.command_evidence.category == "explicit_semantic_operator_conflict"


def test_linked_and_unlinked_payloads_round_trip_strictly() -> None:
    body = "alpha beta gamma delta epsilon zeta eta theta"
    linked = link_statements([_tex("tex-a", body)], [_llm("part-1#0", body)])[0]
    unlinked = link_statements(
        [_tex("tex-b", body)],
        [_llm("part-1#1", "unrelated words do not clear the fixed gate")],
    )[0]

    assert StatementLinkDecision.from_payload(linked.to_payload()) == linked
    assert StatementLinkDecision.from_payload(unlinked.to_payload()) == unlinked

    malformed = dict(linked.to_payload())
    malformed["candidate_rank"] = 1
    with pytest.raises(ValueError, match="invalid vocabulary"):
        StatementLinkDecision.from_payload(malformed)


def test_production_payload_contains_no_research_classification_vocabulary() -> None:
    body = "alpha beta gamma delta epsilon zeta eta theta"
    decisions = link_statements(
        [_tex("tex-a", body), _tex("tex-b", "unrelated source statement")],
        [_llm("part-1#0", body)],
    )
    serialized = json.dumps(
        [decision.to_payload() for decision in decisions],
        sort_keys=True,
    )

    for forbidden in (
        "confirmed",
        "selected",
        "retained",
        "tier",
        "family",
        "disposition",
        "candidate_rank",
        "top_k",
    ):
        assert forbidden not in serialized


def test_explicit_sequence_indices_forbid_crossing_exact_links() -> None:
    alpha = "A complete alpha theorem with enough unique stable content tokens."
    beta = "A complete beta lemma with enough different stable content tokens."
    tex_rows = [
        StatementLinkTexRow(
            "tex-alpha", PreparedStatementContent.from_text(alpha), sequence_index=0
        ),
        StatementLinkTexRow(
            "tex-beta", PreparedStatementContent.from_text(beta), sequence_index=1
        ),
    ]
    llm_rows = [
        StatementLinkLlmRow(
            "part#beta", PreparedStatementContent.from_text(beta), sequence_index=0
        ),
        StatementLinkLlmRow(
            "part#alpha", PreparedStatementContent.from_text(alpha), sequence_index=1
        ),
    ]

    pairs = _linked_pairs(link_statements(tex_rows, llm_rows))

    assert len(pairs) == 1
    assert pairs <= {
        ("tex-alpha", "part#alpha"),
        ("tex-beta", "part#beta"),
    }


def test_monotone_partial_gate_links_a_large_llm_truncation() -> None:
    complete = (
        "Every compact metric space admits a finite epsilon net and every "
        "sequence has a convergent subsequence with its limit in the space."
    )
    partial = "Every compact metric space admits a finite epsilon net"

    [decision] = link_statements(
        [
            StatementLinkTexRow(
                "tex-a", PreparedStatementContent.from_text(complete), sequence_index=0
            )
        ],
        [
            StatementLinkLlmRow(
                "part#0", PreparedStatementContent.from_text(partial), sequence_index=0
            )
        ],
    )

    assert decision.outcome == "linked"
    assert decision.exact_safe is False
    assert decision.scores is not None
    assert decision.scores.multiset_recall < 0.8
    assert decision.scores.multiset_precision == 1.0
