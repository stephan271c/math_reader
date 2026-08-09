"""Public TeX/LLM Markdown-fragment reconciliation API."""

from doc_processing.matching.content import ContentGateThresholds, ContentMatchScores

from .contracts import (
    CanonicalProofDecision,
    PageHintSearchCounts,
    RECONCILIATION_POLICY_VERSION,
    RECONCILIATION_SCHEMA_VERSION,
    ReconciledStatementPayload,
    ReconciliationPolicy,
    ReconciliationResult,
    StatementFragmentDecision,
    StatementPairDecision,
    StatementTextOrigin,
    TexAuthorNumberDecision,
    TexProofAdmissionDecision,
    TexRenderAdmissionDecision,
)
from .location import locate_ocr_content
from .reconciler import reconcile_statements
from .statement_identity import StatementIdentityDecision

__all__ = [
    "ContentGateThresholds",
    "ContentMatchScores",
    "CanonicalProofDecision",
    "PageHintSearchCounts",
    "RECONCILIATION_POLICY_VERSION",
    "RECONCILIATION_SCHEMA_VERSION",
    "ReconciledStatementPayload",
    "ReconciliationPolicy",
    "ReconciliationResult",
    "StatementFragmentDecision",
    "StatementIdentityDecision",
    "StatementPairDecision",
    "StatementTextOrigin",
    "TexAuthorNumberDecision",
    "TexProofAdmissionDecision",
    "TexRenderAdmissionDecision",
    "locate_ocr_content",
    "reconcile_statements",
]
