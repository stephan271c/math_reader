from __future__ import annotations

from dataclasses import dataclass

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
    ambig_min_composite: float = REF_MATCH_AMBIG_MIN_COMPOSITE
    ambig_min_edit: float = REF_MATCH_AMBIG_MIN_EDIT
    high_min_composite: float = REF_MATCH_HIGH_MIN_COMPOSITE
    high_min_edit: float = REF_MATCH_HIGH_MIN_EDIT
    margin_min: float = REF_MATCH_MARGIN_MIN
    composite_weights: ReferenceFuzzyWeights = ReferenceFuzzyWeights()
