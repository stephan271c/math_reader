from __future__ import annotations

from dataclasses import replace

import pytest

from doc_processing.matching.content import PreparedStatementContent
from doc_processing.matching.statement_alignment import (
    DEFINITIVE_STATEMENT_ALIGNMENT_POLICY,
    NoLinkReason,
    OrderedStatementRow,
)
from research_pipeline.s06_analysis.evaluate_union_reference_verifier import (
    _matches_from_report,
)
from research_pipeline.s06_analysis.statement_verifier.reference_analysis import (
    analyze_references,
)
from research_pipeline.s06_analysis.statement_verifier.types import (
    Candidate,
    GoldPaper,
    GoldStatement,
    ResolvedReferenceIndex,
)
from research_pipeline.s06_analysis.statement_verifier.v1 import (
    EVIDENCE_V1_BASELINE_PROFILE,
    RECALL_FIRST_2026_POLICY_ID,
    STRONG_FIRST_2026_POLICY_ID,
    compare_paper_v1,
    compare_statement_pair_v1,
    historical_checkpoint_by_id,
    policy_profile_by_id,
    run_production_baseline,
    v1_reference_adapter,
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
        normalized_char_count=len(text),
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
        normalized_char_count=len(text),
        part_file="paper_part_001.json",
        part_number=1,
        index_in_part=index,
        raw_statement_type=raw_type or statement_type,
    )


def test_baseline_calls_canonical_matcher_and_matches_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import research_pipeline.s06_analysis.statement_verifier.v1 as v1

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

    canonical = v1.align_statements
    calls: list[object] = []

    def counted(*args: object, **kwargs: object) -> object:
        calls.append(kwargs.get("order_contract"))
        return canonical(*args, **kwargs)

    monkeypatch.setattr(v1, "align_statements", counted)
    research = run_production_baseline(
        source_rows, candidate_rows, order_contract="trusted"
    )
    assert calls == ["trusted"]
    assert {
        (edge.source_id, edge.candidate_id) for edge in research.selected_edges
    } == {("tex-alpha", "part#0"), ("tex-beta", "part#1")}


def test_historical_discovery_lane_explicitly_uses_untrusted_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import research_pipeline.s06_analysis.statement_verifier.v1 as v1

    observed: list[object] = []
    canonical = v1.align_statements

    def counted(*args: object, **kwargs: object) -> object:
        observed.append(kwargs.get("order_contract"))
        return canonical(*args, **kwargs)

    monkeypatch.setattr(v1, "align_statements", counted)
    compare_paper_v1(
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

    baseline = compare_paper_v1(gold, candidates)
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

    matches = compare_paper_v1(gold, candidates)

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

    matches = compare_paper_v1(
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
    structurally_different = compare_paper_v1(
        [_gold(1, r"For all $\frac{n}{k}$ the bound holds.")],
        [_candidate(0, r"For all $\binom{n}{k}$ the bound holds.")],
    )[0]
    suggestion = compare_paper_v1(
        [_gold(1, "alpha beta gamma delta epsilon")],
        [_candidate(0, "alpha beta")],
        collect_diagnostics=True,
    )[0]

    assert structurally_different.identity_selected is True
    assert structurally_different.identity_confirmed is True
    assert structurally_different.confirmation_disposition == "confirmed"
    assert structurally_different.index_eligible is True
    assert suggestion.identity_selected is False
    assert suggestion.identity_confirmed is False
    assert suggestion.index_eligible is False
    assert suggestion.best_candidate is not None


def test_type_and_completeness_metadata_cannot_change_core_assignment() -> None:
    text = "Every compact alpha space has a finite beta cover."
    source = _gold(1, text, statement_type="theorem", raw_type="Theorem")
    candidate = _candidate(0, text, statement_type="lemma", raw_type="Lemma")

    mismatch = compare_paper_v1([source], [candidate])[0]
    aligned = compare_paper_v1(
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

    [adapted] = v1_reference_adapter([mismatch])
    assert adapted.reference_candidate is not None
    assert adapted.reference_candidate.type == "lemma"
    assert adapted.best_same_type_candidate is None
    assert adapted.best_cross_type_candidate is None
    assert _matches_from_report({"matches": [adapted.to_dict()]}) == [adapted]


def test_reference_analysis_uses_confirmed_cross_type_identity_and_gold_offsets() -> (
    None
):
    target = _gold(1, "Every compact alpha space has a finite beta cover.")
    source = replace(
        _gold(2, "The gamma construction follows from Theorem 1."),
        references=(
            {
                "raw": "Theorem 1",
                "kind": "absolute",
                "target": "1",
                "target_collection": "statements",
                "target_index": 0,
            },
        ),
    )
    matches = v1_reference_adapter(
        compare_paper_v1(
            [target, source],
            [
                _candidate(7, target.content_raw, statement_type="lemma"),
                _candidate(8, source.content_raw, statement_type="lemma"),
            ],
        )
    )
    restored = _matches_from_report({"matches": [match.to_dict() for match in matches]})
    report, _ = analyze_references(
        GoldPaper(statements=(target, source)),
        restored,
        ResolvedReferenceIndex(
            report_path="resolved_statements.json",
            candidate_global_to_statement={
                7: {"references": []},
                8: {
                    "references": [
                        {"raw": "Theorem 1", "kind": "absolute", "resolved_index": 3}
                    ]
                },
            },
            global_index_by_resolved={3: 7, 4: 8},
            part_position_to_statement={},
        ),
        unavailable_reason=None,
        include_diagnostics=True,
    )

    assert report.summary is not None
    assert report.summary.found_total == 1
    assert report.summary.correct_link_total == 1
    assert report.summary.missing_link_total == 0


def test_diagnostic_collection_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    source = _gold(1, "Every compact alpha space has a finite beta cover.")
    candidates = [
        _candidate(0, source.content_raw),
        _candidate(1, "A different weak alpha observation."),
    ]
    import research_pipeline.s06_analysis.statement_verifier.v1 as v1

    original = v1.PreparedStatementContent.from_text
    calls = 0

    def counted(text: str) -> PreparedStatementContent:
        nonlocal calls
        calls += 1
        return original(text)

    monkeypatch.setattr(v1.PreparedStatementContent, "from_text", counted)
    baseline = compare_paper_v1([source], candidates)[0]
    assert calls == 3
    assert baseline.alternatives == ()

    calls = 0
    diagnostic = compare_paper_v1([source], candidates, collect_diagnostics=True)[0]
    assert calls == 3
    assert len(diagnostic.alternatives) == 1
    assert diagnostic.identity_selected == baseline.identity_selected
    assert diagnostic.identity_confirmed == baseline.identity_confirmed
    assert diagnostic.index_eligible == baseline.index_eligible


def test_pair_analysis_is_derived_from_shared_evidence() -> None:
    evidence = compare_statement_pair_v1(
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


def test_reference_adapter_exposes_confirmed_selected_edges() -> None:
    safe = compare_paper_v1(
        [_gold(1, "Every compact alpha space has a finite beta cover.")],
        [_candidate(0, "Every compact alpha space has a finite beta cover.")],
    )[0]
    structurally_different = compare_paper_v1(
        [_gold(2, r"For all $\frac{n}{k}$ the bound holds.")],
        [_candidate(1, r"For all $\binom{n}{k}$ the bound holds.")],
    )[0]

    adapted_safe, adapted_structural = v1_reference_adapter(
        [safe, structurally_different]
    )
    assert adapted_safe.result == "matched"
    assert adapted_safe.reference_candidate is not None
    assert adapted_structural.result == "matched"
    assert adapted_structural.reference_candidate is not None


def test_baseline_profile_pins_shared_core_assignment() -> None:
    payload = EVIDENCE_V1_BASELINE_PROFILE.to_dict()

    assert payload["primary_assignment"] == {
        "method": "canonical_definitive_production_matcher",
        "one_to_one": True,
        "trusted_order_monotonic": True,
        "crossing_or_untrusted_order_independent": True,
    }
    assert payload["shared_core_policy"] == (
        DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.to_payload()
    )
    assert EVIDENCE_V1_BASELINE_PROFILE.semantic_hash == (
        "e010119ad38cd9b48bd0825044381a370a952f350008018decc5a39fba982f12"
    )
