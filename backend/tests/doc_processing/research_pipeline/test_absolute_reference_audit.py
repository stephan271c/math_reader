from __future__ import annotations

from doc_processing.research_pipeline.s06_analysis.absolute_reference_audit import (
    ABSOLUTE_REFERENCE_AUDIT_CONTRACT_VERSION,
    BASELINE_NAMES,
    BaselinePrediction,
    DuplicateReferenceReviewRow,
    ProgrammaticAbsoluteReferenceAudit,
    build_duplicate_candidate_review_set,
    evaluate_duplicate_reference_baselines,
)


def _predictions(selected: int | None, reason: str) -> dict[str, BaselinePrediction]:
    return {
        baseline: BaselinePrediction(selected_index=selected, reason=reason)
        for baseline in BASELINE_NAMES
    }


def test_duplicate_reference_review_set_and_metrics_are_cluster_aware() -> None:
    duplicate = DuplicateReferenceReviewRow(
        paper_id="paper-a",
        source_statement_index=4,
        reference_raw="Lemma 3",
        candidate_indices=(1, 2, 3),
        semantic_clusters=((1, 2), (3,)),
        gold_exact_index=1,
        gold_equivalent_indices=(1, 2),
        external_locator=False,
        strata=("author_system_collision", "extraction_duplicate"),
        predictions=_predictions(2, "duplicate_nearest_offset"),
        tex_overlay_index=1,
    )
    external = DuplicateReferenceReviewRow(
        paper_id="paper-b",
        source_statement_index=8,
        reference_raw="Theorem 2 in [AB12]",
        candidate_indices=(2,),
        semantic_clusters=((2,),),
        gold_exact_index=None,
        gold_equivalent_indices=(),
        external_locator=True,
        strata=("external_citation",),
        predictions=_predictions(None, "external_locator"),
    )
    easy = DuplicateReferenceReviewRow(
        paper_id="paper-c",
        source_statement_index=1,
        reference_raw="Lemma 1",
        candidate_indices=(0,),
        semantic_clusters=((0,),),
        gold_exact_index=0,
        gold_equivalent_indices=(0,),
        external_locator=False,
        strata=(),
        predictions=_predictions(0, "exact_unique_author_label"),
    )

    review_set = build_duplicate_candidate_review_set([easy, external, duplicate])
    metrics = evaluate_duplicate_reference_baselines(review_set)

    assert [row.paper_id for row in review_set] == ["paper-a", "paper-b"]
    staged = metrics["staged_clustering"]
    assert staged["exact_target_accuracy"] == 0.0
    assert staged["semantic_cluster_accuracy"] == 1.0
    assert staged["candidate_recall"] == 1.0
    assert staged["confirmed_resolution_precision"] == 1.0
    assert staged["wrong_edge_rate"] == 0.0
    assert staged["useful_coverage"] == 1.0
    assert staged["external_false_link_rate"] == 0.0
    assert review_set[0].to_payload()["tex_overlay_index"] == 1


def test_candidate_recall_reports_gold_outside_retained_candidates() -> None:
    row = DuplicateReferenceReviewRow(
        paper_id="paper-a",
        source_statement_index=4,
        reference_raw="Lemma 3",
        candidate_indices=(1, 2),
        semantic_clusters=((1,), (2,)),
        gold_exact_index=7,
        gold_equivalent_indices=(7,),
        external_locator=False,
        strata=("repeated_author_label",),
        predictions=_predictions(1, "duplicate_nearest_index"),
    )

    metrics = evaluate_duplicate_reference_baselines([row])["staged_clustering"]

    assert metrics["candidate_recall"] == 0.0
    assert metrics["confirmed_resolution_precision"] == 0.0


def test_unlabeled_retained_candidates_do_not_count_as_false_positives() -> None:
    row = DuplicateReferenceReviewRow(
        paper_id="paper-a",
        source_statement_index=4,
        reference_raw="Lemma 3",
        candidate_indices=(1, 2),
        semantic_clusters=((1,), (2,)),
        gold_exact_index=None,
        gold_equivalent_indices=(),
        external_locator=False,
        strata=("repeated_author_label",),
        predictions=_predictions(1, "duplicate_nearest_index"),
        labeled=False,
    )

    metrics = evaluate_duplicate_reference_baselines([row])["staged_clustering"]

    assert metrics["wrong_edge_rate"] is None
    assert metrics["confirmed_resolution_precision"] is None


def test_programmatic_audit_records_caller_supplied_input_identity() -> None:
    audit = ProgrammaticAbsoluteReferenceAudit(
        corpus_id="review-export-2026-07-25",
        corpus_sha256="a" * 64,
        policy_config_sha256="b" * 64,
        rows=(),
    )

    payload = audit.evaluate_payload()

    assert payload["contract_version"] == ABSOLUTE_REFERENCE_AUDIT_CONTRACT_VERSION
    assert payload["input"] == {
        "corpus_id": "review-export-2026-07-25",
        "corpus_sha256": "a" * 64,
        "policy_config_sha256": "b" * 64,
        "supplied_row_count": 0,
        "review_row_count": 0,
    }
