from __future__ import annotations

from dataclasses import replace

from doc_processing.matching.content import (
    STATEMENT_PREPARATION_VERSION,
    PreparedStatementContent,
)
from doc_processing.matching.statement_alignment import (
    STATEMENT_ALIGNMENT_ALGORITHM_VERSION,
)
from doc_processing.matching.statement_identity import (
    STATEMENT_PAIR_EVIDENCE_VERSION,
)
from doc_processing.reconciliation.contracts import (
    MergedRowRecoveryDecision,
    MergedRowSegmentEvidence,
    ReconciliationResult,
)
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from doc_processing.reconciliation.statement_body_repair import (
    StatementBodyRepairDecision,
)
from doc_processing.reconciliation.statement_linker import (
    STATEMENT_LINKER_VERSION,
    StatementLinkLlmRow,
    StatementLinkTexRow,
    link_statements,
)
from doc_processing.reconciliation.statement_identity import resolve_statement_identity
from doc_processing.references.resolved_graph import StatementTargetIdentity
from doc_processing.references.tex_overlay import (
    TexEdgeDecision,
    TexReferenceProjectionResult,
    TexReferenceProjectionTotals,
)
from tests.doc_processing.reconciliation.scenarios import tex_statement


def _empty_reconciliation() -> ReconciliationResult:
    return ReconciliationResult(
        statements=(),
        statement_text_origins=(),
        tex_to_final_index=(),
        link_decisions=(),
        body_repair_decisions=(),
        proof_decisions=(),
        statement_identity_decisions=(),
    )


def test_observability_counts_only_production_link_and_body_decisions() -> None:
    link_run = link_statements(
        (
            StatementLinkTexRow(
                "tex-0", PreparedStatementContent.from_text("alpha beta gamma delta")
            ),
            StatementLinkTexRow(
                "tex-1", PreparedStatementContent.from_text("not represented anywhere")
            ),
        ),
        (
            StatementLinkLlmRow(
                "part.json#0",
                PreparedStatementContent.from_text("alpha beta gamma delta"),
            ),
        ),
        diagnostics_enabled=True,
    )
    links = link_run.decisions
    repairs = (
        StatementBodyRepairDecision(
            tex_id="tex-0",
            llm_stable_id="part.json#0",
            action="keep",
            reason="already_complete",
        ),
    )
    result = ReconciliationResult(
        statements=(
            {
                "type": "theorem",
                "author_label": None,
                "system_number": "1",
                "inferred": False,
                "statement": "alpha beta gamma delta",
                "proof": None,
                "equations": [],
                "references": [],
                "index": 0,
                "part_file": "part.json",
                "part_statement_index": 0,
            },
        ),
        statement_text_origins=("llm",),
        tex_to_final_index=((0, 0),),
        link_decisions=links,
        body_repair_decisions=repairs,
        proof_decisions=(),
        statement_identity_decisions=(
            resolve_statement_identity(
                statement=replace(
                    tex_statement(0, "alpha beta gamma delta"), tex_id="tex-0"
                ),
                correction_eligibility=links[0].correction_eligibility,
                llm_stable_id="part.json#0",
                original_llm_type="theorem",
                original_llm_author_label=None,
            ),
        ),
        statement_link_diagnostics=link_run.diagnostics,
    )

    summary = ReconciliationObservabilitySummary.from_results(result, projection=None)

    payload = summary.to_payload()
    diagnostics = payload.pop("statement_link_diagnostics")
    assert payload == {
        "policy_version": result.policy_version,
        "statement_link_provenance": {
            "linker_version": STATEMENT_LINKER_VERSION,
            "preparation_version": STATEMENT_PREPARATION_VERSION,
            "evidence_version": STATEMENT_PAIR_EVIDENCE_VERSION,
        },
        "link_counts": {
            "total": 2,
            "linked": 1,
            "unlinked": 1,
            "command_conflicted": 0,
            "identity_conflicted": 0,
            "by_no_link_reason": {"no_admissible_pair": 1},
        },
        "proof_counts": {
            "owned": 0,
            "located": 0,
            "attached": 0,
            "already_complete": 0,
            "abstained": 0,
            "ambiguous": 0,
            "unowned": 0,
            "before_owner": 0,
            "structural_owned": 0,
            "exact_label_owned": 0,
            "ocr_text": 0,
            "tex_text": 0,
            "llm_text": 0,
            "location_abstained": 0,
        },
        "body_repair_counts": {
            "total": 1,
            "kept": 1,
            "replaced_from_ocr": 0,
            "replaced_from_tex": 0,
        },
        "identity_counts": {
            "total": 1,
            "unchanged": 1,
            "corrected_type": 0,
            "corrected_label": 0,
            "corrected_type_and_label": 0,
            "recovered": 0,
            "untrusted_aux": 1,
            "non_primary_label": 0,
            "duplicate_label": 0,
            "ocr_contradiction": 0,
            "ambiguous_conflict": 0,
        },
        "merged_row_recovery_counts": {
            "detected": 0,
            "split_recovered": 0,
            "abstained": 0,
        },
        "reference_projection_outcome": "no_tex",
    }
    assert isinstance(diagnostics, dict)
    assert diagnostics["order_disposition"] == "trusted_monotonic"
    assert diagnostics["source_row_count"] == 2
    assert diagnostics["candidate_row_count"] == 1
    assert diagnostics["retrieved_pair_count"] >= 1
    assert diagnostics["elapsed_ms"] >= 0.0
    event = summary.reconciliation_diagnostic_fields()
    assert event["statement_linker_version"] == STATEMENT_LINKER_VERSION
    assert "statement_alignment_algorithm_version" not in event
    assert event["linked_statement_count"] == 1
    assert event["statement_body_ocr_replacement_count"] == 0
    assert event["label_identity_conflict_count"] == 0
    assert event["merged_row_detected_count"] == 0
    assert event["statement_matcher_diagnostics"] == diagnostics
    assert diagnostics["algorithm_version"] == STATEMENT_ALIGNMENT_ALGORITHM_VERSION
    assert not any(
        key.startswith("statement_matcher_")
        for key in event
        if key != "statement_matcher_diagnostics"
    )

    disabled_summary = ReconciliationObservabilitySummary.from_results(
        replace(result, statement_link_diagnostics=None),
        projection=None,
    )
    assert "statement_link_diagnostics" not in disabled_summary.to_payload()
    assert (
        "statement_matcher_diagnostics"
        not in disabled_summary.reconciliation_diagnostic_fields()
    )
    compact_summary = ReconciliationObservabilitySummary.from_results(
        result,
        projection=None,
        include_details=False,
    )
    assert compact_summary.statement_link_diagnostics is None
    assert "statement_link_diagnostics" not in compact_summary.to_payload()
    assert (
        "statement_matcher_diagnostics"
        not in compact_summary.reconciliation_diagnostic_fields()
    )


def test_observability_reports_split_abstention_and_label_conflict_examples() -> None:
    body = PreparedStatementContent.from_text(
        "Every compact alpha space admits one finite beta cover."
    )
    run = link_statements(
        (
            StatementLinkTexRow(
                "tex-7.8",
                body,
                author_label="7.8",
                canonical_type="example",
            ),
        ),
        (
            StatementLinkLlmRow(
                "part.json#0",
                PreparedStatementContent.from_text(
                    "Every compact alpha space admits one finite cover."
                ),
                author_label="7.7",
                canonical_type="remark",
                start_offset=10,
                end_offset=90,
            ),
        ),
    )
    split = MergedRowRecoveryDecision(
        llm_stable_id="part.json#split",
        llm_label="7.7",
        llm_type="remark",
        llm_start_offset=100,
        llm_end_offset=300,
        action="split_recovered",
        evidence="ordered_complete_ocr_subspans",
        reason="unique_ordered_partition",
        segments=(
            MergedRowSegmentEvidence("tex-owner", "7.7", "remark", 110, 180, "owner"),
            MergedRowSegmentEvidence(
                "tex-recovered", "7.8", "example", 190, 280, "recovered"
            ),
        ),
    )
    abstained = MergedRowRecoveryDecision(
        llm_stable_id="part.json#abstained",
        llm_label="8.1",
        llm_type="theorem",
        llm_start_offset=400,
        llm_end_offset=600,
        action="abstained",
        evidence="strict_differently_labeled_subspan",
        reason="proof_overlap",
        segments=(
            MergedRowSegmentEvidence(
                "tex-candidate", "8.2", "lemma", 450, 550, "candidate"
            ),
        ),
    )
    result = ReconciliationResult(
        statements=(),
        statement_text_origins=(),
        tex_to_final_index=(),
        link_decisions=run.decisions,
        statement_link_identity_conflicts=run.identity_conflicts,
        body_repair_decisions=(),
        proof_decisions=(),
        statement_identity_decisions=(),
        merged_row_recovery_decisions=(split, abstained),
    )

    summary = ReconciliationObservabilitySummary.from_results(result, projection=None)
    event = summary.reconciliation_diagnostic_fields()

    assert event["label_identity_conflict_count"] == 1
    assert event["merged_row_detected_count"] == 2
    assert event["merged_row_split_recovered_count"] == 1
    assert event["merged_row_abstained_count"] == 1
    assert event["label_identity_conflict_examples"][0]["tex_id"] == "tex-7.8"
    assert event["merged_row_recovery_examples"][0]["action"] == "split_recovered"
    assert event["merged_row_recovery_examples"][1]["reason"] == "proof_overlap"
    assert "statement body" not in str(event)
    assert "tex_label" not in event["label_identity_conflict_examples"][0]
    assert "llm_label" not in event["label_identity_conflict_examples"][0]
    for row in event["merged_row_recovery_examples"]:
        assert "llm_label" not in row
        assert all("tex_label" not in segment for segment in row["segments"])

    compact = ReconciliationObservabilitySummary.from_results(
        result,
        projection=None,
        include_details=False,
    ).reconciliation_diagnostic_fields(include_details=False)
    assert "label_identity_conflict_examples" not in compact
    assert "merged_row_recovery_examples" not in compact


def test_projection_observability_reports_fallback_and_bounds_conflict_examples() -> (
    None
):
    expected = StatementTargetIdentity(
        statement_type="example",
        source_label="wmex",
        display_number="7.8",
    )
    observed = StatementTargetIdentity(statement_type="remark")
    decisions = tuple(
        TexEdgeDecision(
            mention_id=("m" * 200) + str(index),
            owner_kind="statement",
            decision="target_identity_conflict",
            source_final_index=147,
            target_final_index=142,
            target_kind="statement",
            reason="target_identity_conflict",
            identity_conflict_fields=("statement_type",),
            expected_identity=expected,
            observed_identity=observed,
        )
        for index in range(6)
    ) + (
        TexEdgeDecision(
            mention_id="missing-target",
            owner_kind="statement",
            decision="target_absent",
            source_final_index=147,
            target_kind="statement",
            reason="target_absent",
            identity_conflict_fields=("target_presence",),
            expected_identity=expected,
            observed_identity=StatementTargetIdentity(),
        ),
    )
    projection = TexReferenceProjectionResult(
        statements=(),
        decisions=decisions,
        totals=TexReferenceProjectionTotals.from_decisions(decisions),
    )

    summary = ReconciliationObservabilitySummary.from_results(
        _empty_reconciliation(),
        projection=projection,
    )
    event = summary.reference_projection_diagnostic_fields()

    assert event["projection_outcome"] == "base_graph_fallback"
    assert event["reference_mention_count"] == 7
    assert event["reference_valid_count"] == 0
    assert event["reference_skipped_conflict_count"] == 7
    examples = event["reference_conflict_examples"]
    assert isinstance(examples, list)
    assert len(examples) == 5
    assert "mention_id" not in examples[0]
    assert "expected_identity" not in examples[0]
    assert "observed_identity" not in examples[0]
    assert "wmex" not in str(examples)
    assert "7.8" not in str(examples)
    assert "statement body" not in str(examples)


def test_missing_target_conflict_has_a_bounded_presence_example() -> None:
    decision = TexEdgeDecision(
        mention_id="missing-target",
        owner_kind="statement",
        decision="target_absent",
        source_final_index=3,
        target_kind="statement",
        reason="target_absent",
        identity_conflict_fields=("target_presence",),
        expected_identity=StatementTargetIdentity(
            statement_type="lemma",
            source_label="lem:key",
            display_number="4.2",
        ),
        observed_identity=StatementTargetIdentity(),
    )
    projection = TexReferenceProjectionResult(
        statements=(),
        decisions=(decision,),
        totals=TexReferenceProjectionTotals.from_decisions((decision,)),
    )

    summary = ReconciliationObservabilitySummary.from_results(
        _empty_reconciliation(),
        projection=projection,
    )
    example = summary.reference_projection_diagnostic_fields()[
        "reference_conflict_examples"
    ][0]

    assert example == {
        "reason_code": "target_absent",
        "conflict_fields": ["target_presence"],
        "source_final_index": 3,
        "target_final_index": None,
    }
