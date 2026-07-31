from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from doc_processing.matching.content import PreparedStatementContent
from doc_processing.reconciliation.statement_linker import StatementLinkTexRow
from doc_processing.research_pipeline.s06_analysis import (
    evaluate_statement_profile_comparison as evaluator,
)
from doc_processing.research_pipeline.s06_analysis.comparable_statement_evaluation import (
    PolicyRun,
    PreparedPaper,
    StatementTruth,
    exact_target_counts_for_run,
    selected_assignment_manifest_sha256,
)
from doc_processing.research_pipeline.s06_analysis.evaluate_statement_checkpoint_comparison import (
    GoldReview,
    LoadedPolicy,
    exact_target_counts_for_policy,
)
from doc_processing.research_pipeline.s06_analysis.evaluate_statement_profile_comparison import (
    _evaluate_slice,
    assignments_from_profile_results,
    exact_target_counts_for_profile_results,
    run_named_profile,
)
from doc_processing.research_pipeline.s06_analysis.exact_target_scoring import (
    ExactTargetCounts,
)
from doc_processing.research_pipeline.s06_analysis.production_statement_repair_replay import (
    ReplayLabel,
    exact_target_counts_for_replay,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.evaluation_v2 import (
    EvaluationPaper,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.engine import (
    EVIDENCE_V2_PAPER_INPUT_HASH_SCHEMA_VERSION,
    evidence_v2_paper_input_sha256_v1,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    Candidate,
    GoldStatement,
)


def _match(
    gold_index: int,
    candidate_index: int | None,
    *,
    selected: bool,
    confirmed: bool,
) -> SimpleNamespace:
    candidate = (
        SimpleNamespace(global_index=candidate_index)
        if candidate_index is not None
        else None
    )
    return SimpleNamespace(
        gold_index=gold_index,
        identity_selected=selected,
        identity_confirmed=confirmed,
        best_candidate=candidate,
    )


def _policy(
    policy_id: str,
    assignments: dict[tuple[str, int], int | None],
    *,
    kind: str = "legacy",
) -> LoadedPolicy:
    return LoadedPolicy(
        policy_id=policy_id,
        kind=kind,
        processed_root=Path("/unused"),
        report_name="unused.json",
        assignments=assignments,
        report_count=1,
        report_paper_ids=("paper",),
        report_manifest_sha256="hash",
        configuration_counts={},
    )


def _gold(index: int, target: int, *strata: str) -> GoldReview:
    return GoldReview(
        paper_id="paper",
        gold_index=index,
        exact_candidate_global_index=target,
        labels=("correct_match",),
        reviewed_candidate_global_indices=(target,),
        strata=tuple(strata),
        review_row_count=1,
    )


def test_all_exact_target_adapters_produce_identical_raw_counts() -> None:
    expected = ExactTargetCounts(
        false_positive=1,
        false_negative=2,
        wrong_target=1,
        missing_assignment_record=1,
        reviewed=2,
        eligible=2,
        exact_target_truth=2,
        assignment_record=1,
        reviewed_assignment=1,
    )

    prepared = PreparedPaper(
        paper_id="paper",
        tex_rows=(
            StatementLinkTexRow(
                "tex-1", PreparedStatementContent.from_text("First statement.")
            ),
            StatementLinkTexRow(
                "tex-2", PreparedStatementContent.from_text("Second statement.")
            ),
        ),
        candidate_rows=(),
        source_input_hashes=(),
    )
    comparable_assignments = (("tex-1", "wrong"),)
    comparable_run = PolicyRun(
        paper_id="paper",
        policy_id="comparable",
        policy_digest="d" * 64,
        origin="historical",
        ordered_input_sha256=prepared.ordered_input_sha256,
        evidence_manifest_sha256=None,
        assignments=comparable_assignments,
        selected_assignment_manifest_sha256=selected_assignment_manifest_sha256(
            comparable_assignments
        ),
        order_disposition={},
    )
    comparable_counts = exact_target_counts_for_run(
        prepared,
        comparable_run,
        (
            StatementTruth("paper", "tex-1", "expected-1", True),
            StatementTruth("paper", "tex-2", "expected-2", True),
        ),
    )

    reviews = [_gold(1, 10), _gold(2, 20)]
    checkpoint_counts = exact_target_counts_for_policy(
        reviews,
        _policy("checkpoint", {("paper", 1): 99}),
    )
    profile_counts = exact_target_counts_for_profile_results(
        reviews,
        (("paper", (_match(1, 99, selected=True, confirmed=True),)),),
        boundary="selected",
    )

    replay_labels = {
        ("paper", tex_id): ReplayLabel(
            paper_id="paper",
            tex_id=tex_id,
            review_status="complete",
            expected_llm_stable_id=target,
            expected_repair_action="keep",
            expected_ocr_start_offset=None,
            expected_ocr_end_offset=None,
            expected_final_body_sha256=None,
            wrong_sibling=False,
            wrong_occurrence=False,
            proof_or_equation_duplication=False,
            command_conflict=False,
        )
        for tex_id, target in (("tex-1", "expected-1"), ("tex-2", "expected-2"))
    }
    replay_decisions = {("paper", "tex-1"): {"link": {"llm_stable_id": "wrong"}}}
    replay_counts = exact_target_counts_for_replay(
        replay_labels,
        replay_decisions,
        available_keys=replay_decisions.keys(),
    )

    assert comparable_counts == checkpoint_counts == profile_counts == replay_counts
    assert replay_counts == expected


def _evaluation_paper(
    *, candidate_text: str = "Every group is finite."
) -> EvaluationPaper:
    gold_text = "Every group is finite."
    return EvaluationPaper(
        paper_id="paper",
        gold=[
            GoldStatement(
                index=1,
                statement_type="theorem",
                content_raw=gold_text,
                content_norm="every group is finite",
                tokens=frozenset({"every", "group", "is", "finite"}),
                norm_len=21,
                label=None,
                line_number=None,
                raw_statement_type="theorem",
            )
        ],
        candidates=[
            Candidate(
                global_index=10,
                statement_type="theorem",
                statement_raw=candidate_text,
                statement_norm=candidate_text.lower().rstrip("."),
                tokens=frozenset(candidate_text.lower().rstrip(".").split()),
                norm_len=len(candidate_text.lower().rstrip(".")),
                part_file="paper_part_1.json",
                part_number=1,
                index_in_part=0,
                raw_statement_type="theorem",
            )
        ],
        candidate_file_count=1,
    )


def _current_input_sha256(paper: EvaluationPaper) -> str:
    return evidence_v2_paper_input_sha256_v1(
        paper_id=paper.paper_id,
        gold=paper.gold,
        candidates=paper.candidates,
    )


def _write_build_fixture(
    tmp_path: Path,
    *,
    current_input_sha256: str,
    current_policy_id: str = "evidence-v2-recall-first-2026",
) -> tuple[Path, Path, Path]:
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "case_id,paper_id,gold_index,candidate_global_index,label\n"
        "case,paper,1,10,correct_match\n",
        encoding="utf-8",
    )
    legacy_root = tmp_path / "legacy"
    current_root = tmp_path / "current"
    legacy_report_dir = legacy_root / "paper"
    current_report_dir = current_root / "paper"
    legacy_report_dir.mkdir(parents=True)
    current_report_dir.mkdir(parents=True)
    (legacy_report_dir / "historical.json").write_text(
        json.dumps(
            {
                "paper_id": "paper",
                "config": {
                    "accept_covered": True,
                    "reorder_recovery": True,
                    "strictness_thresholds": {
                        "min_composite": 84.0,
                        "min_token_set": 72.0,
                        "min_partial": 75.0,
                        "min_len_ratio": 0.5,
                    },
                },
                "matches": [
                    {
                        "gold_index": 1,
                        "result": "matched",
                        "best_same_type_candidate": {"global_index": 10},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    frozen_profile = evaluator.historical_checkpoint_by_id(
        evaluator.RECALL_FIRST_2026_POLICY_ID
    )
    (current_report_dir / "current.json").write_text(
        json.dumps(
            {
                "paper_id": "paper",
                "policy_id": current_policy_id,
                "config": {
                    "profile_id": frozen_profile.policy_id,
                    "semantic_sha256": frozen_profile.semantic_sha256,
                },
                "input_manifest": {"corpus_sha256": current_input_sha256},
                "matches": [
                    {
                        "gold_index": 1,
                        "identity_selected": True,
                        "identity_confirmed": True,
                        "best_candidate": {"global_index": 10},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return labels, legacy_root, current_root


def _build_fixture_comparison(
    *,
    labels: Path,
    legacy_root: Path,
    current_root: Path,
) -> dict[str, object]:
    return evaluator.build_profile_comparison(
        labels_csv=labels,
        data_dir=Path("/data"),
        processed_dir=current_root,
        legacy_historical_root=legacy_root,
        current_report_root=current_root,
        challenger_profile_id="production-baseline-v2",
        legacy_historical_report_name="historical.json",
        current_report_name="current.json",
    )


def test_assignments_keep_rejections_distinct_from_missing_records() -> None:
    results = [
        _match(1, 10, selected=True, confirmed=True),
        _match(2, 20, selected=True, confirmed=False),
        _match(3, 30, selected=False, confirmed=False),
    ]

    selected = assignments_from_profile_results(
        [("paper", results)],
        boundary="selected",
    )
    confirmed = assignments_from_profile_results(
        [("paper", results)],
        boundary="confirmed",
    )

    assert selected == {
        ("paper", 1): 10,
        ("paper", 2): 20,
        ("paper", 3): None,
    }
    assert confirmed == {
        ("paper", 1): 10,
        ("paper", 2): None,
        ("paper", 3): None,
    }


def test_assignments_reject_candidate_reuse_within_a_paper() -> None:
    results = [
        _match(1, 10, selected=True, confirmed=True),
        _match(2, 10, selected=True, confirmed=True),
    ]

    with pytest.raises(ValueError, match="assigned candidate 10 more than once"):
        assignments_from_profile_results(
            [("paper", results)],
            boundary="selected",
        )


def test_both_boundaries_reuse_one_matcher_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = SimpleNamespace(
        profile_id="proposed",
        semantic_hash="semantic-hash",
        to_dict=lambda: {"profile_id": "proposed"},
    )
    papers = [EvaluationPaper(paper_id="paper", gold=[], candidates=[])]
    matcher_calls = 0

    def fake_matcher(*args: object, **kwargs: object) -> list[SimpleNamespace]:
        nonlocal matcher_calls
        matcher_calls += 1
        return [
            _match(1, 10, selected=True, confirmed=True),
            _match(2, 20, selected=True, confirmed=False),
        ]

    monkeypatch.setattr(evaluator, "policy_profile_by_id", lambda _: profile)
    monkeypatch.setattr(evaluator, "load_evaluation_papers", lambda **_: papers)
    monkeypatch.setattr(evaluator, "compare_paper_v2", fake_matcher)

    result = run_named_profile(
        profile_id="proposed",
        boundary="both",
        data_dir=Path("/data"),
        processed_dir=Path("/processed"),
        model="model",
        requested_paper_ids={"paper"},
    )

    assert matcher_calls == 1
    assert [policy.kind for policy in result.policies] == [
        "in_memory_selected",
        "in_memory_confirmed",
    ]
    assert result.policies[0].assignments == {
        ("paper", 1): 10,
        ("paper", 2): 20,
    }
    assert result.policies[1].assignments == {
        ("paper", 1): 10,
        ("paper", 2): None,
    }


def test_slice_reports_challenger_wins_and_losses_against_both_baselines() -> None:
    reviews = [_gold(1, 10), _gold(2, 20), _gold(3, 30)]
    historical = _policy(
        "legacy_historical_tuned",
        {("paper", 1): 10, ("paper", 2): 20, ("paper", 3): None},
    )
    current_selected = _policy(
        "current_v2_selected",
        {("paper", 1): 10, ("paper", 2): None, ("paper", 3): None},
        kind="current_selected",
    )
    current_confirmed = _policy(
        "current_v2_confirmed",
        {("paper", 1): None, ("paper", 2): None, ("paper", 3): None},
        kind="current_confirmed",
    )
    challenger = _policy(
        "in_memory_proposed_selected",
        {("paper", 1): 10, ("paper", 2): None, ("paper", 3): 30},
        kind="in_memory_selected",
    )
    confirmed_challenger = _policy(
        "in_memory_proposed_confirmed",
        {("paper", 1): 10, ("paper", 2): None, ("paper", 3): None},
        kind="in_memory_confirmed",
    )

    result = _evaluate_slice(
        reviews,
        historical=historical,
        current_selected=current_selected,
        current_confirmed=current_confirmed,
        challengers=(challenger, confirmed_challenger),
    )

    versus_current = result["paired_comparisons"][
        "in_memory_proposed_selected_vs_current_v2_selected"
    ]
    assert versus_current["challenger_only_correct"] == 1
    assert versus_current["baseline_only_correct"] == 0
    assert versus_current["challenger_net_correct"] == 1

    versus_historical = result["paired_comparisons"][
        "in_memory_proposed_selected_vs_legacy_historical_tuned"
    ]
    assert versus_historical["challenger_only_correct"] == 1
    assert versus_historical["baseline_only_correct"] == 1
    assert versus_historical["challenger_net_correct"] == 0

    confirmed_versus_current = result["paired_comparisons"][
        "in_memory_proposed_confirmed_vs_current_v2_confirmed"
    ]
    assert confirmed_versus_current["challenger_only_correct"] == 1
    assert confirmed_versus_current["baseline_only_correct"] == 0


def test_build_records_verified_checkpoint_corpus_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current_paper = _evaluation_paper()
    labels, legacy_root, current_root = _write_build_fixture(
        tmp_path,
        current_input_sha256=_current_input_sha256(current_paper),
    )

    monkeypatch.setattr(
        evaluator,
        "load_evaluation_papers",
        lambda **_: [current_paper],
    )
    monkeypatch.setattr(
        evaluator,
        "compare_paper_v2",
        lambda *_args, **_kwargs: [_match(1, 10, selected=True, confirmed=True)],
    )

    payload = _build_fixture_comparison(
        labels=labels,
        legacy_root=legacy_root,
        current_root=current_root,
    )

    assert payload["corpus_compatibility"] == {
        "paper_input_hash_schema_version": (
            EVIDENCE_V2_PAPER_INPUT_HASH_SCHEMA_VERSION
        ),
        "identity_semantics": (
            "same SHA-256 means the paper id, ordered TeX gold statements, and "
            "ordered LLM candidate identities/text are byte-for-byte equivalent "
            "under the verifier's canonical JSON payload"
        ),
        "requested_paper_count": 1,
        "fresh_current_paper_count": 1,
        "legacy_paper_count": 1,
        "frozen_current_manifest_verified_paper_count": 1,
        "legacy_current_identity_verified_paper_count": 1,
        "missing_fresh_current_paper_ids": [],
        "missing_legacy_paper_ids": [],
        "frozen_current_manifest_mismatch_count": 0,
        "legacy_current_identity_mismatch_count": 0,
        "frozen_current_policy_identity": {
            "policy_id": "evidence-v2-recall-first-2026",
            "profile_id": "evidence-v2-recall-first-2026",
            "semantic_sha256": (
                "c4fc53f270ce0f778f29e9720c80fe775cc1a72e87817186a17bf22c10511725"
            ),
        },
    }


def test_build_rejects_frozen_current_input_manifest_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current_paper = _evaluation_paper()
    labels, legacy_root, current_root = _write_build_fixture(
        tmp_path,
        current_input_sha256="0" * 64,
    )
    monkeypatch.setattr(
        evaluator,
        "load_evaluation_papers",
        lambda **_: [current_paper],
    )
    monkeypatch.setattr(evaluator, "compare_paper_v2", lambda *_a, **_kw: [])

    with pytest.raises(ValueError, match="do not match frozen-current"):
        _build_fixture_comparison(
            labels=labels,
            legacy_root=legacy_root,
            current_root=current_root,
        )


def test_build_rejects_legacy_current_candidate_identity_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current_paper = _evaluation_paper()
    legacy_paper = _evaluation_paper(candidate_text="Every group is infinite.")
    labels, legacy_root, current_root = _write_build_fixture(
        tmp_path,
        current_input_sha256=_current_input_sha256(current_paper),
    )

    def fake_load_evaluation_papers(**kwargs: object) -> list[EvaluationPaper]:
        return [
            legacy_paper
            if Path(str(kwargs["processed_dir"])) == legacy_root
            else current_paper
        ]

    monkeypatch.setattr(
        evaluator,
        "load_evaluation_papers",
        fake_load_evaluation_papers,
    )
    monkeypatch.setattr(evaluator, "compare_paper_v2", lambda *_a, **_kw: [])

    with pytest.raises(ValueError, match="identities differ"):
        _build_fixture_comparison(
            labels=labels,
            legacy_root=legacy_root,
            current_root=current_root,
        )


def test_build_rejects_unexpected_frozen_current_policy_identity(
    tmp_path: Path,
) -> None:
    current_paper = _evaluation_paper()
    labels, legacy_root, current_root = _write_build_fixture(
        tmp_path,
        current_input_sha256=_current_input_sha256(current_paper),
        current_policy_id="not-the-frozen-profile",
    )

    with pytest.raises(ValueError, match="unexpected V2 policy identity"):
        _build_fixture_comparison(
            labels=labels,
            legacy_root=legacy_root,
            current_root=current_root,
        )
