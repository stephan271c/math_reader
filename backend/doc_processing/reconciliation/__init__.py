"""Public TeX/LLM/OCR reconciliation API."""

from .contracts import (
    ProofReconciliation,
    RECONCILIATION_SCHEMA_VERSION,
    ReconciliationPolicy,
    ReconciliationResult,
    ReconciliationScores,
    ReconciliationTotals,
    TexStatementReconciliation,
)
from .location import locate_ocr_content
from .reconciler import build_reconciliation_identity, reconcile_statements

__all__ = [
    "ProofReconciliation",
    "RECONCILIATION_SCHEMA_VERSION",
    "ReconciliationPolicy",
    "ReconciliationResult",
    "ReconciliationScores",
    "ReconciliationTotals",
    "TexStatementReconciliation",
    "build_reconciliation_identity",
    "locate_ocr_content",
    "reconcile_statements",
]
