from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from doc_processing.matching.content import PreparedStatementContent
from doc_processing.reconciliation.statement_linker import (
    StatementLinkLlmRow,
    StatementLinkTexRow,
)
from doc_processing.research_pipeline.s06_analysis.comparable_statement_evaluation import (
    ExactTargetCounts,
    ExactTargetTruth,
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
    prepare_replay_paper,
    report_bytes,
    run_production_replay,
    run_shared_core_policy,
    score_policy_run,
    score_exact_targets,
    sum_exact_target_counts,
    truth_records_from_replay,
    truth_records_from_rows,
)
from doc_processing.research_pipeline.s06_analysis.production_statement_repair_replay import (
    load_labels,
    load_papers,
)
from doc_processing.research_pipeline.s06_analysis.statement_alignment_replay import (
    align_statements_with_replayed_evidence,
)


FIXTURE_ROOT = (
    Path(__file__).parents[2] / "fixtures" / "production_statement_repair_replay"
)
PAPERS = FIXTURE_ROOT / "papers.jsonl"
LABELS = FIXTURE_ROOT / "labels.jsonl"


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


def test_replay_adapter_uses_production_identities_and_order() -> None:
    papers = load_papers(PAPERS)
    development = next(row for row in papers if row.paper_id == "paper-development")

    prepared = prepare_replay_paper(development)

    assert [row.tex_id for row in prepared.tex_rows] == [
        "tex-a",
        "tex-extra",
        "tex-negative",
    ]
    assert [row.sequence_index for row in prepared.tex_rows] == [0, 1, 2]
    assert [row.llm_stable_id for row in prepared.candidate_rows] == [
        "part-dev.json#0",
        "part-dev.json#1",
    ]
    assert prepared.source_input_hashes[0][0] == "canonical-production-replay"
    assert len(prepared.source_input_hashes[0][1]) == 64


def test_complete_replay_labels_become_exhaustive_exact_target_truth() -> None:
    papers = load_papers(PAPERS)

    truths = truth_records_from_replay(papers, load_labels(LABELS))

    assert len(truths) == 3
    by_key = {row.key: row for row in truths}
    positive = by_key[("paper-development", "tex-a")]
    negative = by_key[("paper-development", "tex-negative")]
    assert positive.exact_candidate_id == "part-dev.json#0"
    assert positive.candidate_search_exhaustive is True
    assert positive.strata == ("development",)
    assert negative.exact_candidate_id is None
    assert negative.candidate_search_exhaustive is True


def test_production_replay_calls_the_research_adapter_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from doc_processing.research_pipeline.s06_analysis import (
        comparable_statement_evaluation as evaluation,
    )

    paper = _paper()
    equivalent = _paper()
    manifest = build_evidence_manifest(paper)
    canonical = evaluation.align_statements_with_replayed_evidence
    calls: list[object] = []

    def counted(*args: object, **kwargs: object) -> object:
        calls.append(kwargs.get("order_contract"))
        return canonical(*args, **kwargs)

    monkeypatch.setattr(evaluation, "align_statements_with_replayed_evidence", counted)

    replay = run_production_replay(paper, manifest)

    assert calls == ["untrusted"]
    assert paper.ordered_input_sha256 == equivalent.ordered_input_sha256
    assert manifest.sha256 == build_evidence_manifest(equivalent).sha256
    assert replay.assignment_by_tex == {
        "tex-1": "part-1.json#0",
        "tex-2": "part-2.json#0",
    }
    assert replay.order_disposition["unresolved_include"] is True


def test_evidence_manifest_sorts_stable_ids_independent_of_document_order() -> None:
    paper = PreparedPaper(
        paper_id="nonlexical-ids",
        tex_rows=(
            StatementLinkTexRow("tex-2", _prepared("Second."), sequence_index=0),
            StatementLinkTexRow("tex-10", _prepared("Tenth."), sequence_index=1),
        ),
        candidate_rows=(
            StatementLinkLlmRow("part#2", _prepared("Second."), sequence_index=0),
            StatementLinkLlmRow("part#10", _prepared("Tenth."), sequence_index=1),
        ),
        source_input_hashes=(("main.tex", "a" * 64),),
        candidate_file_count=1,
    )

    manifest = build_evidence_manifest(paper)
    keys = [
        (source_id, candidate_id) for source_id, candidate_id, _ in manifest.records
    ]

    assert keys == sorted(keys)


def test_shared_core_reuses_manifest_without_recollecting_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = _paper()
    manifest = build_evidence_manifest(paper)

    def fail_recollection(*args: object, **kwargs: object) -> object:
        raise AssertionError("pair evidence was recomputed")

    monkeypatch.setattr(
        "doc_processing.research_pipeline.s06_analysis."
        "comparable_statement_evaluation.collect_statement_pair_evidence",
        fail_recollection,
    )
    first = run_shared_core_policy(
        paper,
        manifest,
        origin="shared_core_challenger",
    )
    second = run_shared_core_policy(
        paper,
        manifest,
        origin="shared_core_challenger",
    )

    assert first.assignments == second.assignments
    assert first.evidence_manifest_sha256 == manifest.sha256


@pytest.mark.parametrize("corruption", ["missing", "extra"])
def test_research_replay_rejects_incomplete_pair_universe(corruption: str) -> None:
    paper = _paper()
    manifest = build_evidence_manifest(paper)
    records = list(manifest.records)
    integrity = list(manifest.evidence_integrity)
    if corruption == "missing":
        records.pop()
        integrity.pop()
    else:
        records.append(("unknown-source", "unknown-candidate", records[0][2]))
        integrity.append(("unknown-source", "unknown-candidate", "0" * 64))
        records.sort(key=lambda row: (row[0], row[1]))
        integrity.sort(key=lambda row: (row[0], row[1]))
    corrupted = replace(
        manifest,
        records=tuple(records),
        evidence_integrity=tuple(integrity),
    )

    with pytest.raises(ValueError, match="pair universe"):
        run_production_replay(paper, corrupted)


def test_research_replay_rejects_mistyped_evidence() -> None:
    paper = _paper()
    manifest = build_evidence_manifest(paper)
    evidence: dict[tuple[str, str], object] = dict(manifest.by_pair)
    evidence[next(iter(evidence))] = object()

    with pytest.raises(TypeError, match="must be typed"):
        align_statements_with_replayed_evidence(
            paper.source_rows(),
            paper.llm_rows(),
            source_manifest=manifest.source_manifest,
            candidate_manifest=manifest.candidate_manifest,
            evidence_by_pair=evidence,  # type: ignore[arg-type]
            evidence_integrity=manifest.evidence_integrity,
            order_contract="untrusted",
        )


def test_research_replay_rejects_typed_evidence_swapped_between_valid_pairs() -> None:
    paper = _paper()
    manifest = build_evidence_manifest(paper)
    evidence = dict(manifest.by_pair)
    first, second = tuple(evidence)[:2]
    evidence[first], evidence[second] = evidence[second], evidence[first]

    with pytest.raises(ValueError, match="wrong prepared rows"):
        align_statements_with_replayed_evidence(
            paper.source_rows(),
            paper.llm_rows(),
            source_manifest=manifest.source_manifest,
            candidate_manifest=manifest.candidate_manifest,
            evidence_by_pair=evidence,
            evidence_integrity=manifest.evidence_integrity,
            order_contract="untrusted",
        )


@pytest.mark.parametrize("corruption", ["stable_id", "content_sha256"])
def test_research_replay_rejects_identity_or_content_manifest_mismatch(
    corruption: str,
) -> None:
    paper = _paper()
    manifest = build_evidence_manifest(paper)
    first = manifest.source_manifest[0]
    changed = replace(
        first,
        **(
            {"stable_id": "wrong-source"}
            if corruption == "stable_id"
            else {"content_sha256": "0" * 64}
        ),
    )
    corrupted = replace(
        manifest,
        source_manifest=(changed, *manifest.source_manifest[1:]),
    )

    with pytest.raises(ValueError, match="prepared row manifest"):
        run_production_replay(paper, corrupted)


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
                "candidate_search_exhaustive": True,
            },
            {
                "paper_id": "paper",
                "tex_id": "tex-2",
                "exact_candidate_id": "candidate-2",
                "label": "correct_match",
                "candidate_search_exhaustive": False,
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


def test_canonical_exact_target_scorer_owns_every_assignment_outcome() -> None:
    truths = {
        "correct": ExactTargetTruth("a"),
        "none": ExactTargetTruth("b"),
        "wrong": ExactTargetTruth("c"),
        "negative": ExactTargetTruth(None, candidate_search_exhaustive=True),
        "missing": ExactTargetTruth("e"),
    }

    counts = score_exact_targets(
        truths,
        {
            "correct": "a",
            "none": None,
            "wrong": "other",
            "negative": None,
        },
    )

    assert counts == ExactTargetCounts(
        true_positive=1,
        false_positive=1,
        false_negative=3,
        wrong_target=1,
        no_assignment=1,
        missing_assignment_record=1,
        reviewed=5,
        eligible=5,
        exact_target_truth=4,
        exhaustive_no_target_truth=1,
        assignment_record=4,
        reviewed_assignment=2,
    )
    assert counts.render()["precision_wilson_95"] is not None


def test_spurious_link_against_exhaustive_no_target_truth_is_a_wrong_link() -> None:
    counts = score_exact_targets(
        {"statement": ExactTargetTruth(None, candidate_search_exhaustive=True)},
        {"statement": "spurious"},
    )

    assert counts.false_positive == 1
    assert counts.wrong_target == 0
    assert counts.render()["precision"] == 0.0
    assert counts.render()["reviewed_wrong_link_rate"] == 1.0


def test_wrong_target_rate_uses_every_reviewed_false_positive() -> None:
    counts = score_exact_targets(
        {"statement": ExactTargetTruth("expected")},
        {"statement": "wrong"},
    )

    assert counts.false_positive == 1
    assert counts.false_negative == 1
    assert counts.wrong_target == 1
    assert counts.render()["reviewed_wrong_link_rate"] == 1.0


def test_missing_assignment_records_preserve_positive_and_negative_truth() -> None:
    positive = score_exact_targets(
        {"statement": ExactTargetTruth("expected")},
        {},
        available_keys=(),
    )
    negative = score_exact_targets(
        {"statement": ExactTargetTruth(None, candidate_search_exhaustive=True)},
        {},
        available_keys=(),
    )

    assert positive.missing_assignment_record == 1
    assert positive.false_negative == 1
    assert negative.missing_assignment_record == 1
    assert negative.false_negative == 0


def test_summed_counts_render_aggregate_wrong_targets_and_wilson_interval() -> None:
    total = sum_exact_target_counts(
        [
            score_exact_targets(
                {"paper-1": ExactTargetTruth("expected")},
                {"paper-1": "wrong"},
            ),
            score_exact_targets(
                {"paper-2": ExactTargetTruth("expected")},
                {"paper-2": "expected"},
            ),
        ]
    )

    assert (total.false_positive, total.false_negative, total.wrong_target) == (
        1,
        1,
        1,
    )
    assert total.render()["precision_wilson_95"] == [0.094531, 0.905469]


def test_evidence_and_assignment_lookup_are_materialized_once() -> None:
    paper = _paper()
    manifest = build_evidence_manifest(paper)
    run = run_production_replay(paper, manifest)

    assert manifest.by_pair is manifest.by_pair
    assert run.assignment_by_tex is run.assignment_by_tex


def test_end_to_end_recall_requires_exhaustive_candidate_search_truth() -> None:
    paper = _paper()
    manifest = build_evidence_manifest(paper)
    run = run_production_replay(paper, manifest)
    partial = (
        StatementTruth("paper", "tex-1", "part-1.json#0", True),
        StatementTruth("paper", "tex-2", "part-2.json#0", False),
    )
    exhaustive = tuple(
        replace(row, candidate_search_exhaustive=True) for row in partial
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
    challenger = _run(
        paper,
        (("tex-1", "part-1.json#0"), ("tex-2", None)),
        policy_id="fixture-challenger",
    )
    challenger = replace(
        challenger,
        origin="shared_core_challenger",
        ordered_input_sha256=baseline.ordered_input_sha256,
        evidence_manifest_sha256=baseline.evidence_manifest_sha256,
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
    challenger = _run(
        paper,
        (("tex-1", "part-1.json#0"), ("tex-2", None)),
        policy_id="fixture-challenger",
    )
    challenger = replace(
        challenger,
        origin="shared_core_challenger",
        ordered_input_sha256=baseline.ordered_input_sha256,
        evidence_manifest_sha256=baseline.evidence_manifest_sha256,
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
            origin="historical",  # type: ignore[arg-type]
        )
