"""Public TeX/LLM/OCR reconciliation API."""

from doc_processing.matching.content import ContentGateThresholds, ContentMatchScores

from .contracts import (
    FidelityAction,
    FidelityOutcome,
    ProofDecision,
    RECONCILIATION_SCHEMA_VERSION,
    ReconciledStatementPayload,
    ReconciliationPolicy,
    ReconciliationResult,
    StatementDecision,
    StatementFidelityDecision,
    StatementTextOrigin,
)
from .location import locate_ocr_content
from .reconciler import reconcile_statements

__all__ = [
    "ContentGateThresholds",
    "ContentMatchScores",
    "FidelityAction",
    "FidelityOutcome",
    "ProofDecision",
    "RECONCILIATION_SCHEMA_VERSION",
    "ReconciledStatementPayload",
    "ReconciliationPolicy",
    "ReconciliationResult",
    "StatementDecision",
    "StatementFidelityDecision",
    "StatementTextOrigin",
    "locate_ocr_content",
    "reconcile_statements",
]
