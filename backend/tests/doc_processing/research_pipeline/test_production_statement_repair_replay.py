from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from doc_processing.research_pipeline.s06_analysis import (
    production_statement_repair_replay as replay,
)
from doc_processing.research_pipeline.s06_analysis.exact_target_scoring import (
    ExactTargetCounts,
    ExactTargetTruth,
    score_exact_targets,
)


FIXTURE_ROOT = (
    Path(__file__).parents[2] / "fixtures" / "production_statement_repair_replay"
)
PAPERS = FIXTURE_ROOT / "papers.jsonl"
LABELS = FIXTURE_ROOT / "labels.jsonl"


def _tex_id(decision: dict[str, object]) -> str:
    return str(decision["link"]["tex_id"])  # type: ignore[index]


def _replace_decision(
    decisions: tuple[dict[str, object], ...],
    *,
    tex_id: str,
    replacement: dict[str, object],
) -> tuple[dict[str, object], ...]:
    return tuple(
        replacement if _tex_id(decision) == tex_id else decision
        for decision in decisions
    )


def _linking_payload(
    counts: ExactTargetCounts, *, true_negative: int
) -> dict[str, object]:
    return {
        "true_positive": counts.true_positive,
        "false_positive": counts.false_positive,
        "false_negative": counts.false_negative,
        "true_negative": true_negative,
        **{
            key: value
            for key, value in counts.render().items()
            if key not in {"true_positive", "false_positive", "false_negative"}
        },
    }


def _run(output: Path, *, input_root: Path = FIXTURE_ROOT) -> dict[str, object]:
    return replay.run_replay(
        papers_path=PAPERS,
        labels_path=LABELS,
        output_dir=output,
        input_roots=(input_root,),
        run_id="fixture-run-v1",
        code_version="fixture-code-v1",
        exclusions=("no live providers",),
        reproduction_command=(
            "python -m doc_processing.research_pipeline.s06_analysis."
            "production_statement_repair_replay --run-id fixture-run-v1"
        ),
    )


def test_checked_jsonl_parses_complete_positive_and_negative_labels() -> None:
    papers = replay.load_papers(PAPERS)
    labels = replay.load_labels(LABELS)

    assert [(paper.paper_id, paper.split) for paper in papers] == [
        ("paper-confirmation", "confirmation"),
        ("paper-development", "development"),
    ]
    by_key = {label.key: label for label in labels}
    positive = by_key[("paper-development", "tex-a")]
    negative = by_key[("paper-development", "tex-negative")]
    assert positive.expected_repair_action == "replace_from_ocr"
    assert positive.expected_ocr_start_offset == 0
    assert positive.expected_ocr_end_offset == 66
    assert negative.expected_llm_stable_id is None
    assert negative.expected_repair_action is None

    development = next(
        paper for paper in papers if paper.paper_id == "paper-development"
    )
    tex_result = replay._tex_result_from_replay(development)
    assert tex_result.statements[0].span.source_file == "paper.tex"
    assert tex_result.statements[0].source_order == 0
    assert tex_result.statements[0].document_position is not None
    assert tex_result.statements[0].document_position.segment_order == 0
    assert tex_result.statements[0].source_labels == ("thm:a",)
    assert tex_result.statements[0].type_mapping == "legacy_unknown"
    assert tex_result.statement_display_projections["tex-a"].status == "rendered"
    assert tex_result.proof_candidates[0].proof_id == "tex-proof-0"
    assert tex_result.proof_candidates[0].source_order == 2
    assert tex_result.proof_candidates[0].ownership == replay.ProofOwnershipResolution(
        status="none", claim_kind="none"
    )


def test_replay_adapter_matches_canonical_raw_exact_target_counts() -> None:
    labels = {label.key: label for label in replay.load_labels(LABELS)}
    decisions = {
        (str(row["paper_id"]), _tex_id(row)): row
        for row in replay._execute_once(replay.load_papers(PAPERS))
    }
    available_keys = decisions.keys()

    replay_counts = replay.exact_target_counts_for_replay(
        labels,
        decisions,
        available_keys=available_keys,
    )
    canonical_counts = score_exact_targets(
        {
            key: ExactTargetTruth(
                label.expected_llm_stable_id,
                candidate_search_exhaustive=True,
            )
            for key, label in labels.items()
            if label.review_status == "complete"
        },
        {
            key: row["link"]["llm_stable_id"]  # type: ignore[index]
            for key, row in decisions.items()
        },
        available_keys=available_keys,
    )

    assert replay_counts == canonical_counts


def test_real_production_linker_and_repairer_emit_every_selected_tex_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"linker": 0, "repairer": 0, "applier": 0}
    real_linker = replay.production_reconciler.link_statements
    real_repairer = replay.production_reconciler.repair_linked_statement
    real_applier = replay.production_reconciler.apply_statement_body_repair

    def observed_linker(*args: object, **kwargs: object) -> object:
        calls["linker"] += 1
        return real_linker(*args, **kwargs)  # type: ignore[arg-type]

    def observed_repairer(*args: object, **kwargs: object) -> object:
        calls["repairer"] += 1
        return real_repairer(*args, **kwargs)  # type: ignore[arg-type]

    def observed_applier(*args: object, **kwargs: object) -> object:
        calls["applier"] += 1
        return real_applier(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        replay.production_reconciler,
        "link_statements",
        observed_linker,
    )
    monkeypatch.setattr(
        replay.production_reconciler, "repair_linked_statement", observed_repairer
    )
    monkeypatch.setattr(
        replay.production_reconciler, "apply_statement_body_repair", observed_applier
    )
    papers = replay.load_papers(PAPERS)
    first = replay._execute_once(papers)
    second = replay._execute_once(papers)

    assert replay._jsonl_bytes(first) == replay._jsonl_bytes(second)
    assert calls == {"linker": 4, "repairer": 6, "applier": 6}
    decisions = {
        (row["paper_id"], row["link"]["tex_id"]): row  # type: ignore[index]
        for row in first
    }
    assert set(decisions) == {
        ("paper-development", "tex-a"),
        ("paper-development", "tex-extra"),
        ("paper-development", "tex-negative"),
        ("paper-confirmation", "tex-confirmation"),
    }
    assert decisions[("paper-development", "tex-a")]["repair"]["action"] == (  # type: ignore[index]
        "replace_from_ocr"
    )
    assert decisions[("paper-development", "tex-extra")]["repair"]["action"] == (  # type: ignore[index]
        "keep"
    )
    assert (
        decisions[("paper-development", "tex-negative")]["link"][  # type: ignore[index]
            "outcome"
        ]
        == "unlinked"
    )


def test_replay_observations_come_from_shared_production_application(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_applier = replay.production_reconciler.apply_statement_body_repair

    def visibly_broken_applier(linked_statement, decision):
        applied = real_applier(linked_statement, decision)
        if decision.action == "replace_from_ocr":
            applied["statement"] = linked_statement.statement
            applied["author_label"] = "mutated-by-test"
        return applied

    monkeypatch.setattr(
        replay.production_reconciler,
        "apply_statement_body_repair",
        visibly_broken_applier,
    )

    rows = replay._execute_once(replay.load_papers(PAPERS))
    repaired = next(
        row
        for row in rows
        if row["paper_id"] == "paper-development" and row["link"]["tex_id"] == "tex-a"  # type: ignore[index]
    )
    observations = repaired["observations"]

    assert observations["final_body_equals_whole_accepted_ocr_span"] is False  # type: ignore[index]
    assert observations["non_body_field_changed"] is True  # type: ignore[index]


def test_replay_preserves_actual_final_union_order_and_tex_mapping() -> None:
    rows = replay._execute_once(replay.load_papers(PAPERS))
    development = [row for row in rows if row["paper_id"] == "paper-development"]
    observations = [row["observations"] for row in development]

    assert {row["tex_to_final_index"] for row in observations} == {0, 1, None}  # type: ignore[index]
    assert all(
        row["ordering_or_mapping_mutation"] is False  # type: ignore[index]
        for row in observations
    )
    assert len({row["final_union_sha256"] for row in observations}) == 1  # type: ignore[index]


def test_replay_rejects_duplicate_original_identity_in_actual_final_union(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_reconcile = replay.production_reconciler.reconcile_statements

    def duplicate_first_row(*args: object, **kwargs: object) -> object:
        result = real_reconcile(*args, **kwargs)  # type: ignore[arg-type]
        if len(result.statements) != 2:
            return result
        duplicated = [deepcopy(result.statements[0]), *deepcopy(result.statements)]
        for index, payload in enumerate(duplicated):
            payload["index"] = index
            payload["system_number"] = str(index + 1)
        return SimpleNamespace(
            statements=tuple(duplicated),
            link_decisions=result.link_decisions,
            body_repair_decisions=result.body_repair_decisions,
            tex_to_final_index=((0, 1), (1, 2)),
        )

    monkeypatch.setattr(
        replay.production_reconciler,
        "reconcile_statements",
        duplicate_first_row,
    )
    development = next(
        paper
        for paper in replay.load_papers(PAPERS)
        if paper.paper_id == "paper-development"
    )

    rows = replay._execute_once((development,))

    assert all(
        row["observations"]["ordering_or_mapping_mutation"] is True  # type: ignore[index]
        for row in rows
    )


def test_unreviewed_non_seed_decision_enters_queue_and_completeness_denominator() -> (
    None
):
    papers = replay.load_papers(PAPERS)
    decisions = replay._execute_once(papers)
    aggregate, queue = replay.evaluate_replay(
        papers=papers,
        labels=replay.load_labels(LABELS),
        decisions=decisions,
        deterministic=True,
    )

    assert aggregate["evaluation_status"] == "evaluation_incomplete"
    assert aggregate["completeness"] == {
        "selected_paper_count": 2,
        "replayed_paper_count": 2,
        "decision_denominator": 4,
        "emitted_decision_count": 4,
        "complete_review_count": 3,
        "incomplete_review_count": 0,
        "missing_review_label_count": 1,
        "unreviewed_decision_count": 1,
        "missing_production_decision_count": 0,
        "confirmation_replacement_count": 0,
        "confirmation_replacement_reviewed_count": 0,
    }
    assert len(queue) == 1
    assert queue[0]["paper_id"] == "paper-development"
    assert queue[0]["tex_id"] == "tex-extra"
    assert queue[0]["reason"] == "review_label_missing"
    assert aggregate["linking"] == _linking_payload(
        ExactTargetCounts(
            true_positive=2,
            reviewed=3,
            eligible=3,
            exact_target_truth=2,
            exhaustive_no_target_truth=1,
            assignment_record=3,
            reviewed_assignment=2,
        ),
        true_negative=1,
    )
    assert aggregate["replacement"] == {
        "true_positive": 1,
        "false_positive": 0,
        "false_negative": 0,
        "true_negative": 2,
        "precision": 1.0,
        "recall": 1.0,
    }
    assert aggregate["splits"] == {
        "development": {
            "selected_paper_count": 1,
            "replayed_paper_count": 1,
            "decision_denominator": 3,
            "complete_review_count": 2,
            "linking": _linking_payload(
                ExactTargetCounts(
                    true_positive=1,
                    reviewed=2,
                    eligible=2,
                    exact_target_truth=1,
                    exhaustive_no_target_truth=1,
                    assignment_record=2,
                    reviewed_assignment=1,
                ),
                true_negative=1,
            ),
            "replacement": {
                "true_positive": 1,
                "false_positive": 0,
                "false_negative": 0,
                "true_negative": 1,
                "precision": 1.0,
                "recall": 1.0,
            },
        },
        "confirmation": {
            "selected_paper_count": 1,
            "replayed_paper_count": 1,
            "decision_denominator": 1,
            "complete_review_count": 1,
            "linking": _linking_payload(
                ExactTargetCounts(
                    true_positive=1,
                    reviewed=1,
                    eligible=1,
                    exact_target_truth=1,
                    assignment_record=1,
                    reviewed_assignment=1,
                ),
                true_negative=0,
            ),
            "replacement": {
                "true_positive": 0,
                "false_positive": 0,
                "false_negative": 0,
                "true_negative": 1,
                "precision": None,
                "recall": None,
            },
        },
    }


def test_confusion_and_structural_harm_arithmetic_counts_wrong_ocr_proposal() -> None:
    papers = replay.load_papers(PAPERS)
    decisions = replay._execute_once(papers)
    labels = list(replay.load_labels(LABELS))
    target = next(label for label in labels if label.tex_id == "tex-a")
    labels[labels.index(target)] = replace(
        target,
        expected_ocr_end_offset=65,
        expected_final_body_sha256="0" * 64,
        wrong_sibling=True,
        wrong_occurrence=True,
        proof_or_equation_duplication=True,
        command_conflict=True,
    )

    aggregate, _queue = replay.evaluate_replay(
        papers=papers,
        labels=labels,
        decisions=decisions,
        deterministic=False,
    )

    assert aggregate["replacement"] == {
        "true_positive": 0,
        "false_positive": 1,
        "false_negative": 1,
        "true_negative": 2,
        "precision": 0.0,
        "recall": 0.0,
    }
    harms = aggregate["structural_harms"]
    assert harms["wrong_sibling"] == 1  # type: ignore[index]
    assert harms["wrong_occurrence"] == 1  # type: ignore[index]
    assert harms["proof_or_equation_duplication"] == 1  # type: ignore[index]
    assert harms["command_conflict"] == 1  # type: ignore[index]
    assert harms["partial_ocr_boundary"] == 1  # type: ignore[index]
    assert harms["wrong_final_body"] == 1  # type: ignore[index]
    assert harms["nondeterministic_replay"] == 1  # type: ignore[index]


def test_missing_unlabeled_selected_decision_remains_in_denominator_and_queue() -> None:
    papers = replay.load_papers(PAPERS)
    decisions = tuple(
        row for row in replay._execute_once(papers) if _tex_id(row) != "tex-extra"
    )

    aggregate, queue = replay.evaluate_replay(
        papers=papers,
        labels=replay.load_labels(LABELS),
        decisions=decisions,
        deterministic=True,
    )

    assert aggregate["evaluation_status"] == "evaluation_incomplete"
    assert aggregate["completeness"] == {
        "selected_paper_count": 2,
        "replayed_paper_count": 2,
        "decision_denominator": 4,
        "emitted_decision_count": 3,
        "complete_review_count": 3,
        "incomplete_review_count": 0,
        "missing_review_label_count": 0,
        "unreviewed_decision_count": 0,
        "missing_production_decision_count": 1,
        "confirmation_replacement_count": 0,
        "confirmation_replacement_reviewed_count": 0,
    }
    assert [(row["tex_id"], row["reason"], row["review_status"]) for row in queue] == [
        ("tex-extra", "production_decision_missing", None)
    ]


def test_missing_labeled_selected_decision_and_missing_label_are_disjoint() -> None:
    papers = replay.load_papers(PAPERS)
    decisions = tuple(
        row for row in replay._execute_once(papers) if _tex_id(row) != "tex-a"
    )

    aggregate, queue = replay.evaluate_replay(
        papers=papers,
        labels=replay.load_labels(LABELS),
        decisions=decisions,
        deterministic=True,
    )

    assert aggregate["completeness"] == {
        "selected_paper_count": 2,
        "replayed_paper_count": 2,
        "decision_denominator": 4,
        "emitted_decision_count": 3,
        "complete_review_count": 2,
        "incomplete_review_count": 0,
        "missing_review_label_count": 1,
        "unreviewed_decision_count": 1,
        "missing_production_decision_count": 1,
        "confirmation_replacement_count": 0,
        "confirmation_replacement_reviewed_count": 0,
    }
    assert {(row["tex_id"], row["reason"]) for row in queue} == {
        ("tex-a", "production_decision_missing"),
        ("tex-extra", "review_label_missing"),
    }
    assert aggregate["linking"] == _linking_payload(
        ExactTargetCounts(
            true_positive=1,
            false_negative=1,
            missing_assignment_record=1,
            reviewed=3,
            eligible=3,
            exact_target_truth=2,
            exhaustive_no_target_truth=1,
            assignment_record=2,
            reviewed_assignment=1,
        ),
        true_negative=1,
    )
    assert aggregate["linking"]["recall"] == 0.5  # type: ignore[index]


def test_duplicate_and_unexpected_production_decisions_are_rejected() -> None:
    papers = replay.load_papers(PAPERS)
    decisions = replay._execute_once(papers)
    labels = replay.load_labels(LABELS)
    with pytest.raises(ValueError, match="duplicate paper/TeX"):
        replay.evaluate_replay(
            papers=papers,
            labels=labels,
            decisions=(*decisions, decisions[0]),
            deterministic=True,
        )

    unexpected = deepcopy(decisions[0])
    unexpected["link"]["tex_id"] = "tex-outside-selection"  # type: ignore[index]
    with pytest.raises(ValueError, match="outside selected inputs"):
        replay.evaluate_replay(
            papers=papers,
            labels=labels,
            decisions=(*decisions, unexpected),
            deterministic=True,
        )

    with pytest.raises(ValueError, match="label key is outside selected inputs"):
        replay.evaluate_replay(
            papers=papers,
            labels=(*labels, replace(labels[0], tex_id="tex-outside-selection")),
            decisions=decisions,
            deterministic=True,
        )


def test_incomplete_review_is_separate_from_a_missing_label() -> None:
    papers = replay.load_papers(PAPERS)
    labels = list(replay.load_labels(LABELS))
    confirmation = next(label for label in labels if label.tex_id == "tex-confirmation")
    labels[labels.index(confirmation)] = replace(
        confirmation,
        review_status="incomplete",
    )

    aggregate, queue = replay.evaluate_replay(
        papers=papers,
        labels=labels,
        decisions=replay._execute_once(papers),
        deterministic=True,
    )

    completeness = aggregate["completeness"]
    assert completeness["complete_review_count"] == 2  # type: ignore[index]
    assert completeness["incomplete_review_count"] == 1  # type: ignore[index]
    assert completeness["missing_review_label_count"] == 1  # type: ignore[index]
    assert completeness["unreviewed_decision_count"] == 2  # type: ignore[index]
    assert completeness["missing_production_decision_count"] == 0  # type: ignore[index]
    assert {(row["tex_id"], row["reason"]) for row in queue} == {
        ("tex-confirmation", "review_incomplete"),
        ("tex-extra", "review_label_missing"),
    }


def test_negative_link_replacement_proposal_counts_fp_and_reviewed_harms() -> None:
    papers = replay.load_papers(PAPERS)
    decisions = replay._execute_once(papers)
    proposed = deepcopy(next(row for row in decisions if _tex_id(row) == "tex-a"))
    proposed["link"]["tex_id"] = "tex-negative"  # type: ignore[index]
    proposed["repair"]["tex_id"] = "tex-negative"  # type: ignore[index]
    decisions = _replace_decision(
        decisions,
        tex_id="tex-negative",
        replacement=proposed,
    )
    labels = list(replay.load_labels(LABELS))
    negative = next(label for label in labels if label.tex_id == "tex-negative")
    labels[labels.index(negative)] = replace(
        negative,
        wrong_sibling=True,
        wrong_occurrence=True,
        proof_or_equation_duplication=True,
        command_conflict=True,
    )

    aggregate, _queue = replay.evaluate_replay(
        papers=papers,
        labels=labels,
        decisions=decisions,
        deterministic=True,
    )

    assert aggregate["linking"] == _linking_payload(
        ExactTargetCounts(
            true_positive=2,
            false_positive=1,
            reviewed=3,
            eligible=3,
            exact_target_truth=2,
            exhaustive_no_target_truth=1,
            assignment_record=3,
            reviewed_assignment=3,
        ),
        true_negative=0,
    )
    assert aggregate["replacement"] == {
        "true_positive": 1,
        "false_positive": 1,
        "false_negative": 0,
        "true_negative": 1,
        "precision": 0.5,
        "recall": 1.0,
    }
    harms = aggregate["structural_harms"]
    assert harms["wrong_sibling"] == 1  # type: ignore[index]
    assert harms["wrong_occurrence"] == 1  # type: ignore[index]
    assert harms["proof_or_equation_duplication"] == 1  # type: ignore[index]
    assert harms["command_conflict"] == 1  # type: ignore[index]
    assert harms["partial_ocr_boundary"] == 0  # type: ignore[index]
    assert harms["wrong_final_body"] == 0  # type: ignore[index]


def test_wrong_positive_link_replacement_counts_link_and_replacement_errors() -> None:
    papers = replay.load_papers(PAPERS)
    decisions = replay._execute_once(papers)
    wrong_link = deepcopy(next(row for row in decisions if _tex_id(row) == "tex-a"))
    wrong_link["link"]["llm_stable_id"] = "part-dev.json#1"  # type: ignore[index]
    decisions = _replace_decision(
        decisions,
        tex_id="tex-a",
        replacement=wrong_link,
    )

    aggregate, _queue = replay.evaluate_replay(
        papers=papers,
        labels=replay.load_labels(LABELS),
        decisions=decisions,
        deterministic=True,
    )

    assert aggregate["linking"] == _linking_payload(
        ExactTargetCounts(
            true_positive=1,
            false_positive=1,
            false_negative=1,
            wrong_target=1,
            reviewed=3,
            eligible=3,
            exact_target_truth=2,
            exhaustive_no_target_truth=1,
            assignment_record=3,
            reviewed_assignment=2,
        ),
        true_negative=1,
    )
    assert aggregate["replacement"] == {
        "true_positive": 0,
        "false_positive": 1,
        "false_negative": 1,
        "true_negative": 2,
        "precision": 0.0,
        "recall": 0.0,
    }
    harms = aggregate["structural_harms"]
    assert harms["partial_ocr_boundary"] == 0  # type: ignore[index]
    assert harms["wrong_final_body"] == 0  # type: ignore[index]


@pytest.mark.parametrize(
    ("review_status", "reviewed_count"),
    [("complete", 1), ("incomplete", 0)],
)
def test_confirmation_proposals_report_review_completeness(
    review_status: str,
    reviewed_count: int,
) -> None:
    papers = replay.load_papers(PAPERS)
    decisions = replay._execute_once(papers)
    confirmation = deepcopy(
        next(row for row in decisions if _tex_id(row) == "tex-confirmation")
    )
    template = next(row for row in decisions if _tex_id(row) == "tex-a")
    confirmation["repair"] = deepcopy(template["repair"])
    confirmation["repair"]["tex_id"] = "tex-confirmation"  # type: ignore[index]
    confirmation["repair"]["llm_stable_id"] = "part-confirm.json#0"  # type: ignore[index]
    decisions = _replace_decision(
        decisions,
        tex_id="tex-confirmation",
        replacement=confirmation,
    )
    labels = list(replay.load_labels(LABELS))
    confirmation_label = next(
        label for label in labels if label.tex_id == "tex-confirmation"
    )
    labels[labels.index(confirmation_label)] = replace(
        confirmation_label,
        review_status=review_status,  # type: ignore[arg-type]
    )

    aggregate, _queue = replay.evaluate_replay(
        papers=papers,
        labels=labels,
        decisions=decisions,
        deterministic=True,
    )

    completeness = aggregate["completeness"]
    assert completeness["confirmation_replacement_count"] == 1  # type: ignore[index]
    assert completeness["confirmation_replacement_reviewed_count"] == reviewed_count  # type: ignore[index]


def test_completeness_category_invariants_hold_for_selected_tex_denominator() -> None:
    papers = replay.load_papers(PAPERS)
    decisions = replay._execute_once(papers)
    aggregate, _queue = replay.evaluate_replay(
        papers=papers,
        labels=replay.load_labels(LABELS),
        decisions=decisions,
        deterministic=True,
    )
    completeness = aggregate["completeness"]

    assert (
        completeness["emitted_decision_count"]
        + completeness[  # type: ignore[operator,index]
            "missing_production_decision_count"
        ]
        == completeness["decision_denominator"]
    )
    assert (
        completeness["complete_review_count"]
        + completeness[  # type: ignore[operator,index]
            "unreviewed_decision_count"
        ]
        + completeness["missing_production_decision_count"]
        == completeness[  # type: ignore[operator,index]
            "decision_denominator"
        ]
    )


def test_aggregate_is_complete_only_when_every_selected_row_has_complete_review() -> (
    None
):
    papers = replay.load_papers(PAPERS)
    labels = list(replay.load_labels(LABELS))
    keep_template = next(
        label for label in labels if label.tex_id == "tex-confirmation"
    )
    labels.append(
        replace(
            keep_template,
            paper_id="paper-development",
            tex_id="tex-extra",
            expected_llm_stable_id="part-dev.json#1",
        )
    )

    aggregate, queue = replay.evaluate_replay(
        papers=papers,
        labels=labels,
        decisions=replay._execute_once(papers),
        deterministic=True,
    )

    assert aggregate["evaluation_status"] == "complete"
    assert queue == ()
    completeness = aggregate["completeness"]
    assert completeness["decision_denominator"] == 4  # type: ignore[index]
    assert completeness["complete_review_count"] == 4  # type: ignore[index]
    assert completeness["unreviewed_decision_count"] == 0  # type: ignore[index]
    assert completeness["missing_production_decision_count"] == 0  # type: ignore[index]


def test_paper_split_leakage_is_rejected(tmp_path: Path) -> None:
    [first, second] = PAPERS.read_text(encoding="utf-8").splitlines()
    duplicate = json.loads(first)
    duplicate["split"] = "confirmation"
    path = tmp_path / "overlap.jsonl"
    path.write_text(
        "\n".join((first, second, json.dumps(duplicate))) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="paper-disjoint"):
        replay.load_papers(path)


def test_writer_is_byte_stable_immutable_and_refuses_corpus_roots(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    with pytest.raises(ValueError, match="outside corpus input roots"):
        replay.run_replay(
            papers_path=PAPERS,
            labels_path=LABELS,
            output_dir=corpus / "artifacts" / "run",
            input_roots=(corpus,),
            run_id="fixture-run-v1",
            code_version="fixture-code-v1",
            exclusions=(),
            reproduction_command="python -m fixed.replay",
        )

    first = tmp_path / "first"
    second = tmp_path / "second"
    _run(first, input_root=corpus)
    _run(second, input_root=corpus)
    expected = {
        "manifest.json",
        "labels.json",
        "decisions.json",
        "review_queue.json",
        "aggregate.json",
        "report.md",
        "reproduce.txt",
        "SHA256SUMS",
    }
    assert {path.name for path in first.iterdir()} == expected
    assert all(
        (first / name).read_bytes() == (second / name).read_bytes() for name in expected
    )
    checksums = {
        name: digest
        for digest, name in (
            line.split("  ", maxsplit=1)
            for line in (first / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        )
    }
    assert set(checksums) == expected - {"SHA256SUMS"}
    assert all(
        hashlib.sha256((first / name).read_bytes()).hexdigest() == digest
        for name, digest in checksums.items()
    )
    assert (
        json.loads((first / "aggregate.json").read_text(encoding="utf-8"))[
            "deterministic_replay"
        ]
        is True
    )
    queue = json.loads((first / "review_queue.json").read_text(encoding="utf-8"))
    assert queue["schema_version"] == replay.REVIEW_QUEUE_SCHEMA_VERSION
    assert queue["rows"][0]["tex_id"] == "tex-extra"
    assert (first / "reproduce.txt").read_text(encoding="utf-8").endswith("\n")
    manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["reproduction_command"] == (
        "python -m doc_processing.research_pipeline.s06_analysis."
        "production_statement_repair_replay --run-id fixture-run-v1"
    )
    assert manifest["statement_linking_provenance"] == {
        "linker_version": replay.production_linker.STATEMENT_LINKER_VERSION,
        "preparation_version": replay.matching_content.STATEMENT_PREPARATION_VERSION,
        "evidence_version": replay.matching_identity.STATEMENT_PAIR_EVIDENCE_VERSION,
        "algorithm_version": (
            replay.matching_alignment.STATEMENT_ALIGNMENT_ALGORITHM_VERSION
        ),
    }
    assert set(manifest["code_digests"]) == {
        "runner",
        "reconciler",
        "statement_linker",
        "statement_alignment",
        "statement_identity",
        "statement_body_repair",
    }

    with pytest.raises(FileExistsError, match="immutable"):
        _run(first, input_root=corpus)


def test_cli_rejects_research_policy_selection_options() -> None:
    with pytest.raises(SystemExit) as exc_info:
        replay.main(["--policy", "strict"])
    assert exc_info.value.code == 2


def test_cli_generates_a_rerunnable_module_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    def capture(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(replay, "run_replay", capture)
    result = replay.main(
        [
            "--papers-jsonl",
            str(PAPERS),
            "--labels-jsonl",
            str(LABELS),
            "--output-dir",
            str(tmp_path / "output"),
            "--input-root",
            str(FIXTURE_ROOT),
            "--run-id",
            "fixed-run",
            "--code-version",
            "fixed-code",
        ]
    )

    assert result == 0
    command = str(captured["reproduction_command"])
    assert f"-m {replay.MODULE_NAME}" in command
    assert "-m __main__" not in command


def test_production_reconciliation_modules_do_not_import_research_pipeline() -> None:
    production_modules = (
        replay.production_linker,
        replay.production_repair,
        replay.production_reconciler,
    )

    for module in production_modules:
        assert module.__file__ is not None
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "research_pipeline" not in source


def test_real_replay_artifact_and_report_locations_are_ignored_and_untracked() -> None:
    repository = Path(__file__).parents[4]
    generated_paths = (
        "artifacts/production_statement_repair_replay/example/output/aggregate.json",
        "reports/production_statement_repair_replay/example/measurement.md",
    )

    for generated_path in generated_paths:
        ignored = subprocess.run(
            ("git", "check-ignore", "--quiet", generated_path),
            cwd=repository,
            check=False,
        )
        tracked = subprocess.run(
            ("git", "ls-files", "--error-unmatch", generated_path),
            cwd=repository,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        assert ignored.returncode == 0
        assert tracked.returncode != 0
