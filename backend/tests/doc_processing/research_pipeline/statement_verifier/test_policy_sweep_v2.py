from __future__ import annotations

import ast
import inspect

import pytest

from doc_processing.research_pipeline.s06_analysis.statement_verifier.policy_selection import (
    POLICY_SELECTION_SCHEMA_VERSION,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    Candidate,
    GoldStatement,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.v2 import (
    EVIDENCE_V2_BASELINE_PROFILE,
    PRODUCTION_BASELINE_POLICY_ID,
    EvidenceV2PolicyProfile,
    EvidenceV2Settings,
    compare_paper_v2,
    policy_profile_by_id,
    recall_policy_profiles,
)


def test_policy_selection_contract_uses_current_schema() -> None:
    assert POLICY_SELECTION_SCHEMA_VERSION == "statement-verifier-policy-selection-v2"


def _gold(index: int, text: str) -> GoldStatement:
    return GoldStatement(
        index=index,
        statement_type="theorem",
        content_raw=text,
        content_norm=text,
        tokens=frozenset(text.split()),
        norm_len=len(text),
        label=None,
        line_number=index,
        raw_statement_type="theorem",
    )


def _candidate(index: int, text: str) -> Candidate:
    return Candidate(
        global_index=index,
        statement_type="theorem",
        statement_raw=text,
        statement_norm=text,
        tokens=frozenset(text.split()),
        norm_len=len(text),
        part_file="paper_part_001.json",
        part_number=1,
        index_in_part=index,
        raw_statement_type="theorem",
    )


def test_settings_are_complete_validated_and_canonically_hashed() -> None:
    settings = EvidenceV2Settings()
    assert EvidenceV2Settings.from_dict(settings.to_dict()) == settings
    assert len(settings.settings_hash) == 64

    incomplete = settings.to_dict()
    incomplete.pop("min_full_overlap_tokens")
    with pytest.raises(ValueError, match="missing: min_full_overlap_tokens"):
        EvidenceV2Settings.from_dict(incomplete)
    with pytest.raises(ValueError, match="min_full_source_recall"):
        EvidenceV2Settings(min_full_source_recall=1.01)


def test_live_profile_sweep_contains_only_shared_core_interpretations() -> None:
    profiles = recall_policy_profiles()

    assert [profile.profile_id for profile in profiles] == [
        PRODUCTION_BASELINE_POLICY_ID,
    ]
    assert len({profile.semantic_hash for profile in profiles}) == len(profiles)
    assert all(
        profile.to_dict()["primary_assignment"]["method"]
        == "canonical_definitive_production_matcher"
        for profile in profiles
    )


def test_production_baseline_has_no_import_of_historical_matcher() -> None:
    import doc_processing.research_pipeline.s06_analysis.statement_verifier.v2 as v2

    tree = ast.parse(inspect.getsource(v2))
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }

    assert not any(module.endswith("statement_verifier.match") for module in imported)
    assert not any(
        module.endswith("statement_verifier.recovery") for module in imported
    )
    assert "_seed_with_legacy_assignments" not in vars(v2)


def test_profile_metadata_cannot_change_selected_identity() -> None:
    alpha = "Every compact alpha space has a finite beta cover."
    beta = "Every complete gamma space has a countable delta basis."
    gold = [_gold(1, alpha), _gold(2, beta)]
    candidates = [_candidate(0, alpha), _candidate(1, beta)]
    semantic_hash = EVIDENCE_V2_BASELINE_PROFILE.semantic_hash
    baseline = compare_paper_v2(gold, candidates)
    diagnostic = compare_paper_v2(gold, candidates, collect_diagnostics=True)

    def selected(matches):
        return {
            (match.gold_index, match.best_candidate.global_index)
            for match in matches
            if match.identity_selected and match.best_candidate is not None
        }

    assert selected(baseline) == selected(diagnostic) == {(1, 0), (2, 1)}
    assert EVIDENCE_V2_BASELINE_PROFILE.semantic_hash == semantic_hash
    assert "collect_diagnostics" not in str(EVIDENCE_V2_BASELINE_PROFILE.to_dict())


def test_custom_research_settings_classify_but_do_not_tune_assignment() -> None:
    text = "alpha beta gamma delta epsilon zeta"
    candidate = "alpha beta gamma delta epsilon"
    strict = EvidenceV2PolicyProfile(
        profile_id="strict-analysis-only",
        settings=EvidenceV2Settings(
            min_full_source_recall=1.0,
            min_full_candidate_precision=1.0,
            min_full_order_similarity=1.0,
        ),
    )

    baseline = compare_paper_v2([_gold(1, text)], [_candidate(0, candidate)])[0]
    classified = compare_paper_v2(
        [_gold(1, text)], [_candidate(0, candidate)], profile=strict
    )[0]

    assert baseline.identity_selected == classified.identity_selected
    assert (
        baseline.best_candidate is not None
        and classified.best_candidate is not None
        and baseline.best_candidate.global_index
        == classified.best_candidate.global_index
    )
    assert (
        baseline.best_candidate.evidence.tier != classified.best_candidate.evidence.tier
    )


def test_confirmed_is_always_subset_of_selected_for_every_live_profile() -> None:
    gold = [
        _gold(1, "Every compact alpha space has a finite beta cover."),
        _gold(2, r"For all $\frac{n}{k}$ the bound holds."),
    ]
    candidates = [
        _candidate(0, gold[0].content_raw),
        _candidate(1, r"For all $\binom{n}{k}$ the bound holds."),
    ]

    for profile in recall_policy_profiles():
        matches = compare_paper_v2(gold, candidates, profile=profile)
        assert all(
            not match.identity_confirmed or match.identity_selected for match in matches
        )
        selected_candidates = {
            match.best_candidate.global_index
            for match in matches
            if match.identity_selected and match.best_candidate is not None
        }
        assert len(selected_candidates) == sum(
            match.identity_selected for match in matches
        )


def test_baseline_alias_resolves_to_versioned_production_profile() -> None:
    assert policy_profile_by_id("evidence-v2") is EVIDENCE_V2_BASELINE_PROFILE
    assert EVIDENCE_V2_BASELINE_PROFILE.profile_id == PRODUCTION_BASELINE_POLICY_ID
