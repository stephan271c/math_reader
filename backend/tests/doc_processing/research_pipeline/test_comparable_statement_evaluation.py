from __future__ import annotations

from dataclasses import replace

import pytest

from doc_processing.matching.content import (
    ContentGateThresholds,
    PreparedStatementContent,
)
from doc_processing.matching.statement_alignment import StatementAlignmentPolicy
from doc_processing.reconciliation.statement_linker import (
    StatementLinkLlmRow,
    StatementLinkTexRow,
)
from doc_processing.research_pipeline.s06_analysis.comparable_statement_evaluation import (
    PaperOrderDisposition,
    PolicyRun,
    PreparedPaper,
    StatementTruth,
    UnavailableCandidateIdentity,
    assert_comparable_inputs,
    build_comparison_report,
    build_disagreement_queue,
    build_evidence_manifest,
    collapse_truth_records,
    prepare_candidate_payloads,
    report_bytes,
    run_production_replay,
    run_shared_core_policy,
    score_policy_run,
    truth_records_from_rows,
)


def _prepared(text: str) -> PreparedStatementContent:
    return PreparedStatementContent.from_text(text)


def _paper() -> PreparedPaper:
    return PreparedPaper(
        paper_id="paper",
        tex_rows=(
            StatementLinkTexRow(
                "tex-1",
                _prepared("Every finite group has an identity element."),
                sequence_index=0,
            ),
            StatementLinkTexRow(
                "tex-2",
                _prepared(
                    "All commutative rings have unique additive identity elements always."
                ),
                sequence_index=1,
            ),
        ),
        candidate_rows=(
            StatementLinkLlmRow(
                "part-1.json#0",
                _prepared("Every finite group has an identity element."),
                sequence_index=0,
            ),
            StatementLinkLlmRow(
                "part-2.json#0",
                _prepared(
                    "All commutative rings have unique additive identity elements."
                ),
                sequence_index=2,
            ),
            StatementLinkLlmRow(
                "part-2.json#1",
                _prepared("An unrelated statement about topology."),
                sequence_index=3,
            ),
        ),
        unavailable_candidates=(
            UnavailableCandidateIdentity.from_raw(
                stable_id="part-1.json#1",
                sequence_index=1,
                reason="statement_is_not_a_string",
                raw_payload={"statement": 7},
            ),
        ),
        source_input_hashes=(("main.tex", "a" * 64), ("parts.json", "b" * 64)),
        candidate_file_count=2,
        order=PaperOrderDisposition(unresolved_include=True),
    )


def _strict_policy() -> StatementAlignmentPolicy:
    return StatementAlignmentPolicy(
        policy_id="strict-challenger-v1",
        admission_gates=(ContentGateThresholds(99, 1.0, 1.0, 1.0),),
    )


def _run(
    paper: PreparedPaper,
    assignments: tuple[tuple[str, str | None], ...],
    *,
    policy_id: str = "fixture",
) -> PolicyRun:
    from doc_processing.research_pipeline.s06_analysis import (
        comparable_statement_evaluation as evaluation,
    )

    return PolicyRun(
        paper_id=paper.paper_id,
        policy_id=policy_id,
        policy_digest="d" * 64,
        origin="historical",
        ordered_input_sha256=paper.ordered_input_sha256,
        evidence_manifest_sha256="e" * 64,
        assignments=assignments,
        selected_assignment_manifest_sha256=evaluation._digest(
            [list(row) for row in assignments]
        ),
        order_disposition={},
    )


def test_prepared_hash_and_evidence_manifest_are_stable_and_production_matches_direct() -> (
    None
):
    paper = _paper()
    equivalent = _paper()
    manifest = build_evidence_manifest(paper)

    replay = run_production_replay(paper, manifest)

    assert paper.ordered_input_sha256 == equivalent.ordered_input_sha256
    assert manifest.sha256 == build_evidence_manifest(equivalent).sha256
    assert replay.assignment_by_tex == {
        "tex-1": "part-1.json#0",
        "tex-2": "part-2.json#0",
    }
    assert replay.order_disposition["unresolved_include"] is True


def test_policy_sweep_reuses_manifest_without_recollecting_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = _paper()
    manifest = build_evidence_manifest(paper)

    def fail_recollection(*args: object, **kwargs: object) -> object:
        raise AssertionError("pair evidence was recomputed")

    monkeypatch.setattr(
        "doc_processing.matching.statement_alignment.collect_statement_pair_evidence",
        fail_recollection,
    )
    first = run_shared_core_policy(
        paper,
        manifest,
        policy=_strict_policy(),
        origin="shared_core_challenger",
    )
    second = run_shared_core_policy(
        paper,
        manifest,
        policy=_strict_policy(),
        origin="shared_core_challenger",
    )

    assert first.assignments == second.assignments
    assert first.evidence_manifest_sha256 == manifest.sha256


def test_matcher_only_rejects_changed_ordered_inputs_but_extraction_lane_records_change() -> (
    None
):
    paper = _paper()
    manifest = build_evidence_manifest(paper)
    baseline = run_production_replay(paper, manifest)
    changed = replace(
        baseline,
        policy_id="changed",
        ordered_input_sha256="0" * 64,
    )

    with pytest.raises(ValueError, match="identical ordered inputs"):
        assert_comparable_inputs(baseline, changed, lane="matcher_only")

    extraction = assert_comparable_inputs(baseline, changed, lane="regenerated_gold")
    assert extraction == {
        "lane": "regenerated_gold",
        "same_ordered_inputs": False,
        "same_evidence_manifest": True,
        "input_change_expected": True,
    }


def test_truth_collapse_is_deterministic_and_conflicting_targets_fail() -> None:
    duplicate = [
        StatementTruth("paper", "tex-1", "candidate", False, ("random",)),
        StatementTruth("paper", "tex-1", "candidate", True, ("multi_file",)),
    ]

    assert collapse_truth_records(reversed(duplicate)) == (
        StatementTruth(
            "paper",
            "tex-1",
            "candidate",
            True,
            ("multi_file", "random"),
        ),
    )
    with pytest.raises(ValueError, match="conflicting exact truth targets"):
        collapse_truth_records(
            [
                StatementTruth("paper", "tex-1", "a", False),
                StatementTruth("paper", "tex-1", "b", False),
            ]
        )


def test_blank_truth_labels_are_unreviewed_not_negative() -> None:
    truths = truth_records_from_rows(
        [
            {
                "paper_id": "paper",
                "tex_id": "tex-1",
                "exact_candidate_id": "candidate",
                "label": "",
                "candidate_existence_exhaustive": True,
            },
            {
                "paper_id": "paper",
                "tex_id": "tex-2",
                "exact_candidate_id": "candidate-2",
                "label": "correct_match",
                "candidate_existence_exhaustive": False,
            },
        ]
    )

    assert truths == (StatementTruth("paper", "tex-2", "candidate-2", False),)


def test_best_effort_candidate_preparation_preserves_malformed_slot() -> None:
    rows, unavailable = prepare_candidate_payloads(
        [
            {"stable_id": "part#0", "sequence_index": 0, "statement": "Valid."},
            {"stable_id": "part#1", "sequence_index": 1, "statement": 7},
        ]
    )

    assert [row.llm_stable_id for row in rows] == ["part#0"]
    assert unavailable[0].stable_id == "part#1"
    assert unavailable[0].sequence_index == 1
    assert unavailable[0].reason == "statement_is_not_a_nonblank_string"


def test_wrong_target_is_fp_plus_fn_and_surplus_is_separate_from_precision() -> None:
    paper = _paper()
    run = _run(
        paper,
        (("tex-1", "part-2.json#0"), ("tex-2", None)),
    )
    truths = (
        StatementTruth("paper", "tex-1", "part-1.json#0", True),
        StatementTruth("paper", "tex-2", "part-2.json#0", True),
    )

    score = score_policy_run(paper, run, truths)
    quality = score["exact_target_link_quality"]
    coverage = score["operating_coverage"]

    assert quality["true_positive"] == 0
    assert quality["false_positive"] == 1
    assert quality["false_negative"] == 2
    assert quality["wrong_target_count"] == 1
    assert coverage["llm_surplus_unmatched_candidate_count"] == 2
    assert coverage["surplus_semantics"] == "operating_coverage_not_false_positives"
    assert coverage["unavailable_candidate_count"] == 1
    assert coverage["candidate_slot_count"] == 4


def test_end_to_end_recall_requires_exhaustive_candidate_existence_truth() -> None:
    paper = _paper()
    manifest = build_evidence_manifest(paper)
    run = run_production_replay(paper, manifest)
    partial = (
        StatementTruth("paper", "tex-1", "part-1.json#0", True),
        StatementTruth("paper", "tex-2", "part-2.json#0", False),
    )
    exhaustive = tuple(
        replace(row, candidate_existence_exhaustive=True) for row in partial
    )

    assert (
        score_policy_run(paper, run, partial)["end_to_end_tex_recall"]["value"] is None
    )
    assert score_policy_run(paper, run, exhaustive)["end_to_end_tex_recall"] == {
        "value": 1.0,
        "denominator": 2,
        "unavailable_reason": None,
    }


def test_extra_unassigned_candidate_does_not_create_exact_target_false_positive() -> (
    None
):
    paper = _paper()
    manifest = build_evidence_manifest(paper)
    run = run_production_replay(paper, manifest)
    truths = (
        StatementTruth("paper", "tex-1", "part-1.json#0", True),
        StatementTruth("paper", "tex-2", "part-2.json#0", True),
    )

    score = score_policy_run(paper, run, truths)

    assert score["exact_target_link_quality"]["false_positive"] == 0
    assert score["exact_target_link_quality"]["precision"] == 1.0
    assert score["operating_coverage"]["llm_surplus_unmatched_candidate_count"] == 1


def test_disagreement_queue_is_bounded_blind_and_byte_deterministic() -> None:
    paper = _paper()
    manifest = build_evidence_manifest(paper)
    baseline = run_production_replay(paper, manifest)
    challenger = run_shared_core_policy(
        paper,
        manifest,
        policy=_strict_policy(),
        origin="shared_core_challenger",
    )

    first = build_disagreement_queue(
        [paper],
        {"paper": baseline},
        {"paper": challenger},
        {"paper": manifest},
        max_per_stratum=1,
        max_per_paper=1,
    )
    second = build_disagreement_queue(
        [paper],
        {"paper": baseline},
        {"paper": challenger},
        {"paper": manifest},
        max_per_stratum=1,
        max_per_paper=1,
    )

    assert first == second
    assert len(first) == 1
    assert first[0]["blind"] is True
    assert first[0]["direction"] == "production_only"
    assert first[0]["layout"] == "multi_file"
    assert "truth" not in first[0]


def test_report_serialization_excludes_only_generation_timestamp() -> None:
    paper = _paper()
    manifest = build_evidence_manifest(paper)
    baseline = run_production_replay(paper, manifest)
    challenger = run_shared_core_policy(
        paper,
        manifest,
        policy=_strict_policy(),
        origin="shared_core_challenger",
    )
    truths = (
        StatementTruth("paper", "tex-1", "part-1.json#0", True),
        StatementTruth("paper", "tex-2", "part-2.json#0", True),
    )
    report = build_comparison_report(paper, manifest, baseline, challenger, truths)

    assert report_bytes(report | {"generated_at_utc": "first"}) == report_bytes(
        report | {"generated_at_utc": "second"}
    )


def test_historical_origin_cannot_run_live_assignment() -> None:
    paper = _paper()
    manifest = build_evidence_manifest(paper)

    with pytest.raises(ValueError, match="historical assignments cannot seed"):
        run_shared_core_policy(
            paper,
            manifest,
            policy=_strict_policy(),
            origin="historical",  # type: ignore[arg-type]
        )
