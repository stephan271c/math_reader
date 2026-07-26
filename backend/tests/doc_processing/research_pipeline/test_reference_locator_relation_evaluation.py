from __future__ import annotations

from doc_processing.research_pipeline.s06_analysis.evaluate_reference_locator_relations import (
    EVALUATION_SCHEMA_VERSION,
    PairObservation,
    _pair_metric,
    build_evaluation_payload,
)
from doc_processing.research_pipeline.s06_analysis.sweep_reference_fuzzy_params import (
    LabelRecord,
    ResolvedReport,
    build_case_id,
)


def _statement(
    proof: str, references: list[dict[str, object]], *, index: int
) -> dict[str, object]:
    return {
        "index": index,
        "type": "Remark",
        "author_label": "99",
        "system_number": "99",
        "statement": "Remark.",
        "proof": proof,
        "equations": [],
        "references": references,
    }


def _label(
    paper_id: str,
    statement_index: int,
    structured_identity: str,
    programmatic_identity: str,
    label: str,
) -> LabelRecord:
    case_id = build_case_id(
        paper_id,
        statement_index,
        structured_identity,
        programmatic_identity,
    )
    return LabelRecord(
        case_id=case_id,
        paper_id=paper_id,
        statement_index=statement_index,
        structured_identity=structured_identity,
        programmatic_identity=programmatic_identity,
        label=label,
    )


def test_evaluation_separates_labeled_accuracy_from_unlabeled_coverage() -> None:
    paper_id = "fixture-paper"
    reports = [
        ResolvedReport(
            paper_id=paper_id,
            path="fixture/resolved_statements.json",
            statements=[
                _statement(
                    "By Theorem 1 we conclude.",
                    [
                        {
                            "raw": "Theorem 1",
                            "kind": "absolute",
                            "citation": None,
                            "target": "theorem.1",
                        }
                    ],
                    index=11,
                ),
                _statement(
                    "See (2.23).",
                    [
                        {
                            "raw": "(2.27)",
                            "kind": "absolute",
                            "citation": None,
                            "target": None,
                            "equation_labels": ["2.27"],
                            "equation_reference": True,
                        }
                    ],
                    index=14,
                ),
                _statement(
                    "See Theorem 8.",
                    [],
                    index=17,
                ),
            ],
        )
    ]
    prefix_label = _label(
        paper_id,
        11,
        "statement:theorem|theorem.1",
        "statement:theorem|1",
        "correct_pair",
    )
    equation_label = _label(
        paper_id,
        14,
        "equation:2.27",
        "equation:2.23",
        "should_remain_separate",
    )
    labels = {
        prefix_label.case_id: prefix_label,
        equation_label.case_id: equation_label,
    }

    payload = build_evaluation_payload(reports, labels)

    assert payload["schema_version"] == EVALUATION_SCHEMA_VERSION
    v2 = payload["policies"]["relations_v2"]
    assert v2["labeled"]["suggestions"]["candidate_recall"] == 1.0
    assert v2["labeled"]["suggestions"]["rank1_accuracy"] == 0.5
    assert (
        v2["labeled"]["suggestions"]["pair_precision_by_relation"][
            "representation_prefix_removed"
        ]["precision"]
        == 1.0
    )
    assert (
        v2["labeled"]["suggestions"]["pair_precision_by_relation"][
            "same_parent_terminal_number_changed"
        ]["precision"]
        == 0.0
    )
    assert v2["labeled"]["exact_confirmed"]["precision"] is None
    assert v2["unlabeled"]["correctness_metrics"] is None
    assert v2["unlabeled"]["coverage_candidate_total"] >= 0


def test_evaluation_changed_queue_retains_known_review_labels() -> None:
    paper_id = "fixture-paper"
    report = ResolvedReport(
        paper_id=paper_id,
        path="fixture/resolved_statements.json",
        statements=[
            _statement(
                "By Theorem 1 we conclude.",
                [
                    {
                        "raw": "Theorem 1",
                        "kind": "absolute",
                        "citation": None,
                        "target": "theorem.1",
                    }
                ],
                index=11,
            )
        ],
    )
    label = _label(
        paper_id,
        11,
        "statement:theorem|theorem.1",
        "statement:theorem|1",
        "correct_pair",
    )

    payload = build_evaluation_payload([report], {label.case_id: label})

    changed = payload["changed_decision_review_queue"]
    assert len(changed) == 1
    assert changed[0]["case_id"] == label.case_id
    assert changed[0]["change"] == "added_by_relations_v2"
    assert changed[0]["label"] == "correct_pair"
    assert changed[0]["legacy"] is None
    assert changed[0]["relations_v2"]["relation"] == ("representation_prefix_removed")


def test_exact_recall_denominator_includes_missed_labeled_pairs() -> None:
    observed = _label(
        "paper",
        1,
        "statement:theorem|1",
        "statement:theorem|1",
        "correct_pair",
    )
    missed = _label(
        "paper",
        2,
        "statement:theorem|2",
        "statement:theorem|2",
        "correct_pair",
    )
    observation = PairObservation(
        case_id=observed.case_id,
        paper_id="paper",
        statement_index=1,
        structured_identity=observed.structured_identity,
        programmatic_identity=observed.programmatic_identity,
        relation="exact_identity",
        category="statement",
        candidate=False,
        rank1=False,
        confirmed=True,
        reciprocal_best=None,
        order_supported=None,
        disposition=None,
        short_locator=True,
        duplicate_occurrence=False,
    )

    metric = _pair_metric(
        [observation],
        {observed.case_id: observed, missed.case_id: missed},
        expected_relation="exact_identity",
        require_confirmed=True,
    )

    assert metric["true_positive"] == 1
    assert metric["false_negative"] == 1
    assert metric["recall"] == 0.5
