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
from doc_processing.reconciliation.contracts import ReconciliationResult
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
        },
        "body_repair_counts": {
            "total": 1,
            "kept": 1,
            "replaced_from_ocr": 0,
            "replaced_from_tex": 0,
        },
    }
    assert isinstance(diagnostics, dict)
    assert diagnostics["order_disposition"] == "trusted_monotonic"
    assert diagnostics["source_row_count"] == 2
    assert diagnostics["candidate_row_count"] == 1
    assert diagnostics["retrieved_pair_count"] >= 1
    assert diagnostics["elapsed_ms"] >= 0.0
    event = summary.reconciliation_event_payload()
    assert event["statement_linker_version"] == STATEMENT_LINKER_VERSION
    assert "statement_alignment_algorithm_version" not in event
    assert event["linked_statement_count"] == 1
    assert event["statement_body_ocr_replacement_count"] == 0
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
        not in disabled_summary.reconciliation_event_payload()
    )
