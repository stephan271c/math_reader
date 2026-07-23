from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from doc_processing.extraction.statement_pipeline import StatementPipelineResult
from doc_processing.reconciliation.contracts import RECONCILIATION_POLICY_VERSION
from doc_processing.reconciliation.observability import (
    ProofDecisionCounts,
    ReconciliationObservabilitySummary,
    StatementDecisionCounts,
)


def _empty_reconciliation_summary() -> ReconciliationObservabilitySummary:
    return ReconciliationObservabilitySummary(
        policy_version=RECONCILIATION_POLICY_VERSION,
        statement_counts=StatementDecisionCounts(0, 0, 0, 0, 0),
        proof_counts=ProofDecisionCounts(0, 0, 0, 0, 0, 0, 0, 0),
    )


def build_statement_pipeline_result(
    payload: Mapping[str, Any],
    *,
    reconciliation_summary: ReconciliationObservabilitySummary | None = None,
) -> StatementPipelineResult:
    """Build app test doubles through the production result boundary."""

    return StatementPipelineResult.from_pipeline_data(
        chunking=payload["chunking"],
        extraction=payload["extraction"],
        enrichment=payload["enrichment"],
        resolved_statements=payload["resolved_statements"],
        reconciliation_summary=(
            reconciliation_summary or _empty_reconciliation_summary()
        ),
    )


__all__ = ["build_statement_pipeline_result"]
