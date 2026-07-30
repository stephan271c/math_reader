"""Compatibility imports for command evidence now owned by neutral matching."""

from doc_processing.matching.command_evidence import (
    CommandEvidence,
    CommandEvidenceCategory,
    CommandEvidenceSignature,
    classify_command_evidence,
    has_conflicting_command_evidence,
    validate_command_evidence_fields,
)

__all__ = [
    "CommandEvidence",
    "CommandEvidenceCategory",
    "CommandEvidenceSignature",
    "classify_command_evidence",
    "has_conflicting_command_evidence",
    "validate_command_evidence_fields",
]
