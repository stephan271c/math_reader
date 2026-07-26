from __future__ import annotations

import json

import pytest

from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.research_pipeline.s06_analysis.statement_verifier.evaluation_v2 import (
    EvaluationPaper,
    ReviewedPair,
    build_policy_sweep_evaluation,
    build_side_by_side_evaluation,
    validate_paper_disjoint_splits,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.policy_selection import (
    build_policy_selection_report,
    evaluate_promotion_gate,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    Candidate,
    GoldStatement,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.v2 import (
    EVIDENCE_V2_BASELINE_PROFILE,
    RECALL_FIRST_2026_POLICY_ID,
    EvidenceV2Settings,
    compare_paper_v2,
    policy_profile_by_id,
    recall_policy_profiles,
    v2_reference_adapter,
)


def _gold(index: int, text: str) -> GoldStatement:
    normalized = normalize_statement_text(text)
    return GoldStatement(
        index=index,
        statement_type="theorem",
        content_raw=text,
        content_norm=normalized,
        tokens=frozenset(normalized.split()),
        norm_len=len(normalized),
        label=None,
        line_number=index,
        raw_statement_type="theorem",
    )


def _candidate(index: int, text: str) -> Candidate:
    normalized = normalize_statement_text(text)
    return Candidate(
        global_index=index,
        statement_type="theorem",
        statement_raw=text,
        statement_norm=normalized,
        tokens=frozenset(normalized.split()),
        norm_len=len(normalized),
        part_file="paper_part_001.json",
        part_number=1,
        index_in_part=index,
        raw_statement_type="theorem",
    )


def test_settings_require_complete_valid_payload_and_have_canonical_hash() -> None:
    payload = EvidenceV2Settings().to_dict()

    parsed = EvidenceV2Settings.from_dict(dict(reversed(payload.items())))

    assert parsed == EvidenceV2Settings()
    assert parsed.settings_hash == (
        "423991e103d0d0df3f998738a8b1c22d42db706d72df54b2dd08ddf22ea1ffd0"
    )
    with pytest.raises(ValueError, match="missing: alternative_limit"):
        EvidenceV2Settings.from_dict(
            {key: value for key, value in payload.items() if key != "alternative_limit"}
        )
    with pytest.raises(ValueError, match="min_full_source_recall"):
        EvidenceV2Settings(min_full_source_recall=1.01)
    with pytest.raises(ValueError, match="min_full_overlap_tokens"):
        EvidenceV2Settings(
            min_full_overlap_tokens=2,
            min_containment_overlap_tokens=3,
        )
    with pytest.raises(ValueError, match="min_full_order_similarity"):
        EvidenceV2Settings(
            min_full_order_similarity=0.4,
            min_containment_order_similarity=0.5,
        )
    with pytest.raises(ValueError, match="alternative_limit"):
        EvidenceV2Settings(alternative_limit=51)
    selected = policy_profile_by_id(RECALL_FIRST_2026_POLICY_ID)
    assert selected.settings_hash == (
        "859c9529a0c4fd32e0c3a28efd81de73d1576392f013a07ae2083d3946624e42"
    )
    assert selected.semantic_hash == (
        "c4fc53f270ce0f778f29e9720c80fe775cc1a72e87817186a17bf22c10511725"
    )


def test_named_profiles_separate_retention_selection_and_confirmation() -> None:
    source = _gold(1, "Alpha beta gamma delta epsilon establish the conclusion.")
    candidate = _candidate(0, "Alpha beta appear in a partial note.")

    [baseline] = compare_paper_v2(
        [source], [candidate], profile=EVIDENCE_V2_BASELINE_PROFILE
    )
    [rank_one] = compare_paper_v2(
        [source],
        [candidate],
        profile=policy_profile_by_id("evidence-v2-rank1-suggestions"),
    )

    assert baseline.identity_selected is False
    assert baseline.index_eligible is False
    assert rank_one.identity_selected is False
    assert rank_one.identity_confirmed is False
    assert rank_one.index_eligible is True
    assert rank_one.suggestion_only is True
    assert rank_one.best_candidate is not None
    assert rank_one.best_candidate.evidence.failed_gates


def test_selected_profile_preserves_legacy_assignment_and_retains_weak_row() -> None:
    gold = [
        _gold(1, "Every compact alpha space has a finite beta cover."),
        _gold(2, "Gamma delta epsilon establish another conclusion."),
    ]
    candidates = [
        _candidate(0, gold[0].content_raw),
        _candidate(1, "Gamma appears in a partial note."),
    ]

    results = compare_paper_v2(
        gold,
        candidates,
        profile=policy_profile_by_id(RECALL_FIRST_2026_POLICY_ID),
    )

    assert results[0].identity_selected is True
    assert results[0].recovery_phase == "legacy_seed"
    assert results[1].identity_selected is False
    assert results[1].identity_confirmed is False
    assert results[1].index_eligible is True
    assert results[1].suggestion_only is True
    selected_ids = [
        result.best_candidate.global_index
        for result in results
        if result.identity_selected and result.best_candidate is not None
    ]
    assert len(selected_ids) == len(set(selected_ids))


def test_selected_profile_compact_golden_keeps_three_decision_boundaries() -> None:
    exact = _gold(1, "Every compact alpha space has a finite beta cover.")
    weak = _gold(2, "Gamma delta epsilon establish another conclusion.")
    candidates = [
        _candidate(0, exact.content_raw),
        _candidate(1, "Gamma appears in a partial note."),
    ]
    matches = compare_paper_v2(
        [exact, weak],
        candidates,
        profile=policy_profile_by_id(RECALL_FIRST_2026_POLICY_ID),
    )
    serialized = [match.to_dict() for match in matches]
    assert serialized[0]["index_eligible"] is True
    assert serialized[0]["identity_selected"] is True
    assert serialized[0]["identity_confirmed"] is True
    assert serialized[0]["suggestion_only"] is False
    assert serialized[1]["index_eligible"] is True
    assert serialized[1]["identity_selected"] is False
    assert serialized[1]["identity_confirmed"] is False
    assert serialized[1]["suggestion_only"] is True
    report = build_side_by_side_evaluation(
        [EvaluationPaper("paper-golden", [exact, weak], candidates)],
        [
            ReviewedPair("exact", "paper-golden", 1, 0, "correct_match"),
            ReviewedPair("weak", "paper-golden", 2, 1, "correct_match"),
        ],
        v2_profile=policy_profile_by_id(RECALL_FIRST_2026_POLICY_ID),
    )
    metrics = report["labeled_metrics"][RECALL_FIRST_2026_POLICY_ID]

    assert metrics["selected_identity"]["true_positive"] == 1
    assert metrics["selected_identity"]["recall"] == 0.5
    assert metrics["confirmed_identity"]["true_positive"] == 1
    assert metrics["index_eligible"]["true_positive"] == 2
    assert metrics["index_eligible"]["recall"] == 1.0


def test_ambiguous_and_contained_candidates_can_be_retained_without_confirmation() -> (
    None
):
    exact = _gold(1, "A repeated exact statement body appears here.")
    [ambiguous] = compare_paper_v2(
        [exact],
        [_candidate(0, exact.content_raw), _candidate(1, exact.content_raw)],
        profile=policy_profile_by_id("evidence-v2-rank1-suggestions"),
    )
    contained_source = _gold(
        2, "Alpha beta gamma delta epsilon include a trailing condition omega."
    )
    [contained] = compare_paper_v2(
        [contained_source],
        [_candidate(2, "Alpha beta gamma delta epsilon")],
        profile=policy_profile_by_id(RECALL_FIRST_2026_POLICY_ID),
    )

    assert ambiguous.decision_status == "ambiguous"
    assert ambiguous.index_eligible is True
    assert ambiguous.identity_confirmed is False
    assert contained.index_eligible is True
    assert contained.identity_confirmed is False


def test_legacy_seed_is_not_removed_by_v2_tie_detection() -> None:
    source = _gold(1, "A repeated exact statement body appears here.")

    [match] = compare_paper_v2(
        [source],
        [_candidate(0, source.content_raw), _candidate(1, source.content_raw)],
        profile=policy_profile_by_id(RECALL_FIRST_2026_POLICY_ID),
    )

    assert match.identity_selected is True
    assert match.recovery_phase == "legacy_seed"
    assert match.best_candidate is not None
    assert match.best_candidate.global_index == 0


def test_reference_adapter_does_not_attach_unconfirmed_identity() -> None:
    source = _gold(
        1, "Alpha beta gamma delta epsilon include a trailing condition omega."
    )
    [match] = compare_paper_v2(
        [source],
        [_candidate(0, "Alpha beta gamma delta epsilon")],
        profile=policy_profile_by_id(RECALL_FIRST_2026_POLICY_ID),
    )

    [adapted] = v2_reference_adapter([match])

    assert match.index_eligible is True
    assert match.identity_confirmed is False
    assert adapted.result != "matched"
    assert adapted.best_same_type_candidate is None


def test_sweep_metrics_keep_missed_positives_and_ignore_unscorable_labels() -> None:
    source = _gold(1, "Alpha beta gamma delta epsilon establish the conclusion.")
    candidate = _candidate(0, "Alpha beta appear in a partial note.")
    paper = EvaluationPaper("paper-a", [source], [candidate])
    reviews = [
        ReviewedPair("positive", "paper-a", 1, 0, "correct_match"),
        ReviewedPair("unknown", "paper-a", 1, 0, "uncertain"),
    ]
    profile = policy_profile_by_id("evidence-v2-rank1-suggestions")

    report = build_side_by_side_evaluation([paper], reviews, v2_profile=profile)
    metrics = report["labeled_metrics"][profile.profile_id]

    assert metrics["selected_identity"]["false_negative"] == 1
    assert metrics["selected_identity"]["reviewed_pair_count"] == 1
    assert metrics["index_eligible"]["true_positive"] == 1
    assert metrics["candidate_recall_at_k"]["rank_1"] == 1.0
    assert report["review_label_counts"] == {"correct_match": 1, "uncertain": 1}


def test_policy_sweep_is_deterministic_and_semantically_hashed() -> None:
    source = _gold(1, "Every compact alpha space has a finite beta cover.")
    candidate = _candidate(0, source.content_raw)
    paper = EvaluationPaper("paper-a", [source], [candidate])
    reviews = [ReviewedPair("positive", "paper-a", 1, 0, "correct_match")]
    profiles = recall_policy_profiles()[:2]

    first = build_policy_sweep_evaluation(
        [paper], reviews, profiles=profiles, split_name="fixture"
    )
    second = build_policy_sweep_evaluation(
        [paper], reviews, profiles=profiles, split_name="fixture"
    )

    assert first["profile_order"] == [profile.profile_id for profile in profiles]
    assert first["semantic_sha256"] == second["semantic_sha256"]
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert first["label_semantics"]["unlabeled_pairs_are_negatives"] is False


def test_paper_disjoint_validation_rejects_overlap() -> None:
    paper = EvaluationPaper("same-paper", [], [])

    with pytest.raises(ValueError, match="same-paper"):
        validate_paper_disjoint_splits([paper], [paper])


def test_promotion_gate_is_recall_first_with_explicit_guardrails() -> None:
    source = _gold(1, "Every compact alpha space has a finite beta cover.")
    candidate = _candidate(0, source.content_raw)
    profile = policy_profile_by_id(RECALL_FIRST_2026_POLICY_ID)
    report = build_side_by_side_evaluation(
        [EvaluationPaper("paper-a", [source], [candidate])],
        [ReviewedPair("positive", "paper-a", 1, 0, "correct_match")],
        v2_profile=profile,
    )

    gate = evaluate_promotion_gate(report, challenger=profile.profile_id)

    assert gate["recall_gate"]["passed"] is True
    assert gate["guardrails"]["passed"] is True
    assert gate["status"] == "ready_for_separate_rollout_review"


def test_policy_selection_report_is_deterministic_and_rejects_split_leakage() -> None:
    source = _gold(1, "Every compact alpha space has a finite beta cover.")
    candidate = _candidate(0, source.content_raw)
    profile = policy_profile_by_id(RECALL_FIRST_2026_POLICY_ID)
    review = ReviewedPair("positive", "paper-a", 1, 0, "correct_match")
    train = build_side_by_side_evaluation(
        [EvaluationPaper("paper-a", [source], [candidate])],
        [review],
        v2_profile=profile,
    )
    confirmation = build_side_by_side_evaluation(
        [EvaluationPaper("paper-b", [source], [candidate])],
        [ReviewedPair("confirmation", "paper-b", 1, 0, "correct_match")],
        v2_profile=profile,
    )
    kwargs = {
        "train_report": train,
        "confirmation_report": confirmation,
        "challenger": profile.profile_id,
        "original_v2_baseline": {"policy_id": "evidence-v2"},
        "development_frontier": [{"policy_id": profile.profile_id}],
    }

    first = build_policy_selection_report(**kwargs)
    second = build_policy_selection_report(**kwargs)

    assert first == second
    assert len(first["semantic_sha256"]) == 64
    with pytest.raises(ValueError, match="not paper-disjoint"):
        build_policy_selection_report(
            **{**kwargs, "confirmation_report": train},
        )
