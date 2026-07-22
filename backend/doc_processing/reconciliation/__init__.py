"""Public TeX/LLM/OCR reconciliation API."""

from .contracts import (
    ProofDecision,
    RECONCILIATION_SCHEMA_VERSION,
    ReconciliationPolicy,
    ReconciliationResult,
    ReconciliationScores,
    StatementDecision,
)
from .location import locate_ocr_content
from .reconciler import reconcile_statements

__all__ = [
    "ProofDecision",
    "RECONCILIATION_SCHEMA_VERSION",
    "ReconciliationPolicy",
    "ReconciliationResult",
    "ReconciliationScores",
    "StatementDecision",
    "locate_ocr_content",
    "reconcile_statements",
]
