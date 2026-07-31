from __future__ import annotations

from dataclasses import replace

import pytest

from doc_processing.matching.content import PreparedStatementContent
from doc_processing.matching.command_evidence import CommandEvidence
from doc_processing.matching.statement_alignment import (
    DEFINITIVE_STATEMENT_ALIGNMENT_POLICY,
    NoLinkReason,
    OrderedStatementRow,
)
from doc_processing.reconciliation.statement_linker import (
    StatementLinkLlmRow,
    StatementLinkTexRow,
    link_statements,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    Candidate,
    GoldStatement,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.v2 import (
    EVIDENCE_V2_BASELINE_PROFILE,
    RECALL_FIRST_2026_POLICY_ID,
    STRONG_FIRST_2026_POLICY_ID,
    compare_paper_v2,
    compare_statement_pair_v2,
    classify_research_pair,
    historical_checkpoint_by_id,
    policy_profile_by_id,
    run_production_baseline,
    v2_reference_adapter,
)


def _gold(
    index: int,
    text: str,
    *,
    statement_type: str = "theorem",
    raw_type: str | None = None,
) -> GoldStatement:
    return GoldStatement(
        index=index,
        statement_type=statement_type,
        content_raw=text,
        content_norm=text,
        tokens=frozenset(text.split()),
        norm_len=len(text),
        label=None,
        line_number=index,
        raw_statement_type=raw_type or statement_type,
    )


def _candidate(
    index: int,
    text: str,
    *,
    statement_type: str = "theorem",
    raw_type: str | None = None,
) -> Candidate:
    return Candidate(
        global_index=index,
        statement_type=statement_type,
        statement_raw=text,
        statement_norm=text,
        tokens=frozenset(text.split()),
        norm_len=len(text),
        part_file="paper_part_001.json",
        part_number=1,
        index_in_part=index,
        raw_statement_type=raw_type or statement_type,
    )


def test_baseline_calls_canonical_matcher_and_matches_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import doc_processing.research_pipeline.s06_analysis.statement_verifier.v2 as v2

    alpha = PreparedStatementContent.from_text(
        "Every compact alpha space has a finite beta cover."
    )
    beta = PreparedStatementContent.from_text(
        "Every complete gamma space has a countable delta basis."
    )
    source_rows = (
        OrderedStatementRow("tex-alpha", 0, alpha),
        OrderedStatementRow("tex-beta", 1, beta),
    )
    candidate_rows = (
        OrderedStatementRow("part#0", 0, alpha),
        OrderedStatementRow("part#1", 1, beta),
    )

    canonical = v2.align_statements
    calls: list[object] = []

    def counted(*args: object, **kwargs: object) -> object:
        calls.append(kwargs.get("order_contract"))
        return canonical(*args, **kwargs)

    monkeypatch.setattr(v2, "align_statements", counted)
    research = run_production_baseline(
        source_rows, candidate_rows, order_contract="trusted"
    )
    production = link_statements(
        (
            StatementLinkTexRow("tex-alpha", alpha, sequence_index=0),
            StatementLinkTexRow("tex-beta", beta, sequence_index=1),
        ),
        (
            StatementLinkLlmRow("part#0", alpha, sequence_index=0),
            StatementLinkLlmRow("part#1", beta, sequence_index=1),
        ),
    ).decisions

    assert calls == ["trusted"]
    assert {
        (edge.source_id, edge.candidate_id) for edge in research.selected_edges
    } == {
        (row.tex_id, row.llm_stable_id) for row in production if row.outcome == "linked"
    }


def test_historical_discovery_lane_explicitly_uses_untrusted_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import doc_processing.research_pipeline.s06_analysis.statement_verifier.v2 as v2

    observed: list[object] = []
    canonical = v2.align_statements

    def counted(*args: object, **kwargs: object) -> object:
        observed.append(kwargs.get("order_contract"))
        return canonical(*args, **kwargs)

    monkeypatch.setattr(v2, "align_statements", counted)
    compare_paper_v2(
        [_gold(1, "Every compact alpha space has a finite beta cover.")],
        [_candidate(0, "Every compact alpha space has a finite beta cover.")],
    )

    assert observed == ["untrusted"]


def test_production_baseline_uses_order_independent_assignment_for_crossing_anchors() -> (
    None
):
    gold = [
        _gold(1, "Every compact alpha space has a finite beta cover."),
        _gold(2, "Every complete gamma space has a countable delta basis."),
    ]
    candidates = [
        _candidate(0, gold[1].content_raw),
        _candidate(1, gold[0].content_raw),
    ]

    baseline = compare_paper_v2(gold, candidates)
    selected = [
        (match.gold_index, match.best_candidate.global_index)
        for match in baseline
        if match.identity_selected and match.best_candidate is not None
    ]
    assert selected == [(1, 1), (2, 0)]
    assert len({source for source, _ in selected}) == len(selected)
    assert len({candidate for _, candidate in selected}) == len(selected)


def test_untrusted_reordered_fuzzy_pairs_are_both_selected() -> None:
    alpha = "Every compact alpha space has a finite beta cover."
    beta = "Every complete gamma space has a countable delta basis."
    gold = [_gold(1, alpha), _gold(2, beta)]
    candidates = [
        _candidate(0, f"{beta} Clearly."),
        _candidate(1, f"{alpha} Clearly."),
    ]

    matches = compare_paper_v2(gold, candidates)

    assert [
        (match.gold_index, match.best_candidate.global_index)
        for match in matches
        if match.identity_selected and match.best_candidate is not None
    ] == [(1, 1), (2, 0)]


@pytest.mark.parametrize(
    ("size", "reason"),
    [
        (2, "unordered_component_ambiguous"),
        (7, "unordered_component_oversized"),
    ],
)
def test_assignment_diagnostics_preserve_real_canonical_reason(
    size: int,
    reason: NoLinkReason,
) -> None:
    duplicate = "duplicate alpha beta gamma exact complete body"

    matches = compare_paper_v2(
        [_gold(index + 1, duplicate) for index in range(size)],
        [_candidate(index, duplicate) for index in range(size)],
        collect_diagnostics=True,
    )

    assert all(not match.identity_selected for match in matches)
    assert {
        diagnostic.reason
        for match in matches
        for diagnostic in match.assignment_diagnostics
    } == {reason}
    assert all(len(match.assignment_diagnostics) == 1 for match in matches)
    assert all(
        match.assignment_diagnostics[0].to_dict()["reason"] == reason
        for match in matches
    )


def test_confirmation_is_a_filter_of_selected_and_retention_is_not_assignment() -> None:
    conflict = compare_paper_v2(
        [_gold(1, r"For all $\frac{n}{k}$ the bound holds.")],
        [_candidate(0, r"For all $\binom{n}{k}$ the bound holds.")],
    )[0]
    suggestion = compare_paper_v2(
        [_gold(1, "alpha beta gamma delta epsilon")],
        [_candidate(0, "alpha beta")],
        collect_diagnostics=True,
    )[0]

    assert conflict.identity_selected is True
    assert conflict.identity_confirmed is False
    assert conflict.confirmation_disposition == "command_conflict"
    assert conflict.index_eligible is True
    assert suggestion.identity_selected is False
    assert suggestion.identity_confirmed is False
    assert suggestion.index_eligible is False
    assert suggestion.best_candidate is not None


def test_type_and_completeness_metadata_cannot_change_core_assignment() -> None:
    text = "Every compact alpha space has a finite beta cover."
    source = _gold(1, text, statement_type="theorem", raw_type="Theorem")
    candidate = _candidate(0, text, statement_type="lemma", raw_type="Lemma")

    mismatch = compare_paper_v2([source], [candidate])[0]
    aligned = compare_paper_v2(
        [replace(source, statement_type="lemma", raw_statement_type="Lemma")],
        [candidate],
    )[0]

    assert mismatch.identity_selected is True
    assert aligned.identity_selected is True
    assert mismatch.best_candidate is not None
    assert aligned.best_candidate is not None
    assert mismatch.best_candidate.global_index == aligned.best_candidate.global_index
    assert mismatch.type_agreement == "mismatch"
    assert aligned.type_agreement == "exact"


def test_diagnostic_collection_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    source = _gold(1, "Every compact alpha space has a finite beta cover.")
    candidates = [
        _candidate(0, source.content_raw),
        _candidate(1, "A different weak alpha observation."),
    ]
    import doc_processing.research_pipeline.s06_analysis.statement_verifier.v2 as v2

    original = v2.PreparedStatementContent.from_text
    calls = 0

    def counted(text: str) -> PreparedStatementContent:
        nonlocal calls
        calls += 1
        return original(text)

    monkeypatch.setattr(v2.PreparedStatementContent, "from_text", counted)
    baseline = compare_paper_v2([source], candidates)[0]
    assert calls == 3
    assert baseline.alternatives == ()

    calls = 0
    diagnostic = compare_paper_v2([source], candidates, collect_diagnostics=True)[0]
    assert calls == 3
    assert len(diagnostic.alternatives) == 1
    assert diagnostic.identity_selected == baseline.identity_selected
    assert diagnostic.identity_confirmed == baseline.identity_confirmed
    assert diagnostic.index_eligible == baseline.index_eligible


def test_pair_analysis_is_derived_from_shared_evidence() -> None:
    evidence = compare_statement_pair_v2(
        _gold(1, "alpha alpha beta gamma"),
        _candidate(0, "alpha beta beta gamma"),
    )

    assert evidence.shared.multiset_overlap_count == 3
    payload = evidence.to_dict()
    assert payload["shared_evidence"] == evidence.shared.to_payload()
    assert set(payload) == {
        "shared_evidence",
        "type_agreement",
        "failed_gates",
        "tier",
        "reason",
    }


@pytest.mark.parametrize(
    "category",
    [
        "exact_semantic_agreement",
        "one_sided_command_loss",
        "audited_representational_alias",
        "rendered_projection_resolved",
        "unresolved_unknown_command_difference",
        "structural_lossy_command_conflict",
        "explicit_semantic_operator_conflict",
        "unavailable_or_unrenderable",
    ],
)
def test_research_uses_the_canonical_command_category(category: str) -> None:
    base = compare_statement_pair_v2(
        _gold(1, "alpha beta gamma"),
        _candidate(0, "alpha beta gamma"),
    ).shared
    command = CommandEvidence(
        category=category,  # type: ignore[arg-type]
        source_signature=base.command_evidence.source_signature,
        candidate_signature=base.command_evidence.candidate_signature,
    )
    shared = replace(base, command_evidence=command)

    classification = classify_research_pair(
        shared,
        type_agreement="exact",
        settings=EVIDENCE_V2_BASELINE_PROFILE.settings,
    )

    assert classification.shared.command_evidence is command
    shared_payload = classification.to_dict()["shared_evidence"]
    assert isinstance(shared_payload, dict)
    assert shared_payload["command_evidence"] == command.to_payload()


def test_historical_matchers_are_metadata_not_live_profiles() -> None:
    recall = historical_checkpoint_by_id(RECALL_FIRST_2026_POLICY_ID)
    strong = historical_checkpoint_by_id(STRONG_FIRST_2026_POLICY_ID)

    assert recall.execution == "persisted_reports_only"
    assert recall.semantic_sha256 == (
        "c4fc53f270ce0f778f29e9720c80fe775cc1a72e87817186a17bf22c10511725"
    )
    assert strong.semantic_sha256 == (
        "e4c09b2ae1c7f38bc03fd0aa341ce934a62eb452c01d41f3d0600625335155a0"
    )
    with pytest.raises(ValueError, match="frozen historical checkpoint"):
        policy_profile_by_id(RECALL_FIRST_2026_POLICY_ID)
    with pytest.raises(ValueError, match="frozen historical checkpoint"):
        policy_profile_by_id(STRONG_FIRST_2026_POLICY_ID)


def test_reference_adapter_exposes_only_confirmed_selected_edges() -> None:
    safe = compare_paper_v2(
        [_gold(1, "Every compact alpha space has a finite beta cover.")],
        [_candidate(0, "Every compact alpha space has a finite beta cover.")],
    )[0]
    conflict = compare_paper_v2(
        [_gold(2, r"For all $\frac{n}{k}$ the bound holds.")],
        [_candidate(1, r"For all $\binom{n}{k}$ the bound holds.")],
    )[0]

    adapted_safe, adapted_conflict = v2_reference_adapter([safe, conflict])
    assert adapted_safe.result == "matched"
    assert adapted_safe.best_same_type_candidate is not None
    assert adapted_conflict.result == "missing"
    assert adapted_conflict.best_same_type_candidate is None


def test_baseline_profile_pins_shared_core_and_has_no_recovery() -> None:
    payload = EVIDENCE_V2_BASELINE_PROFILE.to_dict()

    assert payload["primary_assignment"] == {
        "method": "canonical_definitive_production_matcher",
        "one_to_one": True,
        "trusted_order_monotonic": True,
        "crossing_or_untrusted_order_independent": True,
    }
    assert payload["shared_core_policy"] == (
        DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.to_payload()
    )
