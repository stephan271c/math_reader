from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal


ReferenceAuditPolicyId = Literal[
    "legacy-composite-v1",
    "named-locator-relations-v2",
]

LEGACY_REFERENCE_AUDIT_POLICY_ID: Final[ReferenceAuditPolicyId] = "legacy-composite-v1"
RELATION_REFERENCE_AUDIT_POLICY_ID: Final[ReferenceAuditPolicyId] = (
    "named-locator-relations-v2"
)
RELATION_REFERENCE_AUDIT_SCHEMA_VERSION: Final[str] = "2.1"
RELATION_REFERENCE_NORMALIZATION_PROFILE_ID: Final[str] = (
    "reference-locator-segments-v2"
)

REF_MATCH_AMBIG_MIN_COMPOSITE = 78.0
REF_MATCH_AMBIG_MIN_EDIT = 72.0
REF_MATCH_HIGH_MIN_COMPOSITE = 88.0
REF_MATCH_HIGH_MIN_EDIT = 82.0
REF_MATCH_MARGIN_MIN = 8.0
REF_MATCH_EDIT_WEIGHT = 0.45
REF_MATCH_PARTIAL_WEIGHT = 0.20
REF_MATCH_PREFIX_WEIGHT = 0.35


@dataclass(frozen=True, slots=True)
class ReferenceFuzzyWeights:
    edit: float = REF_MATCH_EDIT_WEIGHT
    partial: float = REF_MATCH_PARTIAL_WEIGHT
    prefix: float = REF_MATCH_PREFIX_WEIGHT


@dataclass(frozen=True, slots=True)
class ReferenceFuzzyConfig:
    """Frozen legacy composite policy retained for artifact reproduction."""

    ambig_min_composite: float = REF_MATCH_AMBIG_MIN_COMPOSITE
    ambig_min_edit: float = REF_MATCH_AMBIG_MIN_EDIT
    high_min_composite: float = REF_MATCH_HIGH_MIN_COMPOSITE
    high_min_edit: float = REF_MATCH_HIGH_MIN_EDIT
    margin_min: float = REF_MATCH_MARGIN_MIN
    composite_weights: ReferenceFuzzyWeights = ReferenceFuzzyWeights()


@dataclass(frozen=True, slots=True)
class ReferenceRelationConfig:
    """Proposal-only controls for the named-relation V2 audit.

    The edit threshold only bounds the weak ``generic_edit_nearby`` review queue.
    It never confirms a pair or changes one-sided classification.
    """

    generic_edit_candidate_min: float = 70.0
    max_alternatives: int = 3

    def __post_init__(self) -> None:
        if not 0.0 <= self.generic_edit_candidate_min <= 100.0:
            raise ValueError("generic_edit_candidate_min must be between 0 and 100")
        if self.max_alternatives < 1:
            raise ValueError("max_alternatives must be positive")
