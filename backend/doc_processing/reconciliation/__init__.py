"""Public TeX/LLM/OCR reconciliation API."""

from doc_processing.matching.content import ContentGateThresholds, ContentMatchScores

from .contracts import (
    MergedRowRecoveryDecision,
    MergedRowSegmentEvidence,
    ProofDecision,
    RECONCILIATION_POLICY_VERSION,
    RECONCILIATION_SCHEMA_VERSION,
    ReferenceRecoveryAction,
    ReferenceRecoveryDecision,
    ReconciledStatementPayload,
    ReconciliationPolicy,
    ReconciliationResult,
    StatementTextOrigin,
)
from .location import locate_ocr_content
from .reconciler import reconcile_statements
from .statement_body_repair import (
    STATEMENT_BODY_REPAIR_VERSION,
    StatementBodyRepairAction,
    StatementBodyRepairDecision,
    StatementBodyRepairLlmRow,
    apply_statement_body_repair,
    repair_linked_statement,
)
from .statement_linker import (
    STATEMENT_LINKER_VERSION,
    StatementCorrectionEligibility,
    StatementLinkDecision,
    StatementLinkDiagnostics,
    StatementLinkIdentityConflict,
    StatementLinkLlmRow,
    StatementLinkRun,
    StatementLinkTexRow,
    link_statements,
)
from .statement_identity import StatementIdentityDecision

__all__ = [
    "ContentGateThresholds",
    "ContentMatchScores",
    "MergedRowRecoveryDecision",
    "MergedRowSegmentEvidence",
    "ProofDecision",
    "RECONCILIATION_POLICY_VERSION",
    "RECONCILIATION_SCHEMA_VERSION",
    "ReferenceRecoveryAction",
    "ReferenceRecoveryDecision",
    "ReconciledStatementPayload",
    "ReconciliationPolicy",
    "ReconciliationResult",
    "STATEMENT_BODY_REPAIR_VERSION",
    "STATEMENT_LINKER_VERSION",
    "StatementBodyRepairAction",
    "StatementBodyRepairDecision",
    "StatementBodyRepairLlmRow",
    "StatementCorrectionEligibility",
    "StatementLinkDecision",
    "StatementLinkDiagnostics",
    "StatementLinkIdentityConflict",
    "StatementLinkLlmRow",
    "StatementLinkRun",
    "StatementLinkTexRow",
    "StatementIdentityDecision",
    "StatementTextOrigin",
    "apply_statement_body_repair",
    "link_statements",
    "locate_ocr_content",
    "reconcile_statements",
    "repair_linked_statement",
]
