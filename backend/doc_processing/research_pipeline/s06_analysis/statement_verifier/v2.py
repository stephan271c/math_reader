"""Evidence-first V2 statement verification and monotonic assignment.

The historical verifier remains in :mod:`match`.  This module deliberately has
its own result model: body identity, completeness, and predicted-type agreement
are independent facts, and no weighted composite is used for admission or rank.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, fields, replace
import hashlib
import json
from typing import Any, Literal

from rapidfuzz import fuzz

from doc_processing.latex_utils.statements.normalization import (
    StatementBodyKey,
    analyze_statement_text,
)
from .report import clip_text
from .types import (
    Candidate,
    CandidateReport,
    CoverageMetrics,
    GoldStatement,
    MatchResult,
    ReferenceStatementDiff,
    TypeAgreementAxis,
    classify_statement_type_agreement,
)

LEGACY_POLICY_ID = "legacy-2026"
EVIDENCE_V2_POLICY_ID = "evidence-v2"
RECALL_FIRST_2026_POLICY_ID = "evidence-v2-recall-first-2026"
EVIDENCE_V2_ALGORITHM_VERSION = "evidence-v2-algorithm-v1"
EVIDENCE_V2_SCHEMA_VERSION = "statement-verifier-report-v1"
EVIDENCE_V2_REPORT_NAME = "verification_report.evidence-v2.json"
EVIDENCE_V2_MARKDOWN_REPORT_NAME = "verification_report.evidence-v2.md"
EVIDENCE_V2_NORMALIZATION_PROFILE_ID = "statement-verifier-body-v2"
MAX_EVIDENCE_V2_ALTERNATIVES = 50

_UNICODE_MATH_ALIASES = {
    "≥": r"\ge ",
    "≤": r"\le ",
    "→": r"\to ",
    "←": r"\leftarrow ",
    "↔": r"\leftrightarrow ",
    "∈": r"\in ",
    "∉": r"\notin ",
    "⊂": r"\subset ",
    "⊆": r"\subseteq ",
}

# These erased families can change mathematical structure rather than merely
# typography. A count mismatch is therefore a hard warning for fuzzy identity.
_STRUCTURAL_LOSSY_COMMANDS = frozenset(
    {
        "fraction",
        "binomial",
        "hat",
        "overline",
        "tilde",
        "vector",
        "dot-accent",
        "double-dot-accent",
        "underline",
    }
)

EvidenceTier = Literal["exact", "full_body", "contained", "weak", "none"]
IdentityAxis = Literal["exact", "full_body", "contained_or_truncated", "weak", "none"]
CompletenessAxis = Literal[
    "complete", "source_truncated", "candidate_truncated", "uncertain"
]
DecisionStatus = Literal[
    "normalized_exact",
    "full_body_equivalent",
    "contained_or_truncated",
    "recovered_reordered",
    "legacy_seeded",
    "ambiguous",
    "unmatched",
]
RecoveryPhase = Literal["legacy_seed", "primary_monotonic", "reorder_recovery", "none"]
ContainmentDirection = Literal[
    "equal", "candidate_contains_source", "source_contains_candidate", "neither"
]
AmbiguityBehavior = Literal["reject_identity", "retain_suggestion"]


@dataclass(frozen=True, slots=True)
class EvidenceV2Settings:
    """Named V2 operating boundaries; values are not calibrated probabilities."""

    min_full_overlap_tokens: int = 3
    min_full_source_recall: float = 0.80
    min_full_candidate_precision: float = 0.70
    min_full_order_similarity: float = 0.70
    min_containment_overlap_tokens: int = 3
    min_containment_shorter_coverage: float = 0.80
    min_containment_order_similarity: float = 0.45
    allow_command_conflicts: bool = False
    accept_containment_between_full_anchors: bool = False
    alternative_limit: int = 5

    def __post_init__(self) -> None:
        count_fields = (
            "min_full_overlap_tokens",
            "min_containment_overlap_tokens",
            "alternative_limit",
        )
        for name in count_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        threshold_fields = (
            "min_full_source_recall",
            "min_full_candidate_precision",
            "min_full_order_similarity",
            "min_containment_shorter_coverage",
            "min_containment_order_similarity",
        )
        for name in threshold_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number between 0 and 1")
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        for name in (
            "allow_command_conflicts",
            "accept_containment_between_full_anchors",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        if self.min_full_overlap_tokens < self.min_containment_overlap_tokens:
            raise ValueError(
                "min_full_overlap_tokens must be at least "
                "min_containment_overlap_tokens"
            )
        if self.min_full_order_similarity < self.min_containment_order_similarity:
            raise ValueError(
                "min_full_order_similarity must be at least "
                "min_containment_order_similarity"
            )
        if self.alternative_limit > MAX_EVIDENCE_V2_ALTERNATIVES:
            raise ValueError(
                "alternative_limit must not exceed the serialized diagnostic cap "
                f"of {MAX_EVIDENCE_V2_ALTERNATIVES}"
            )

    def to_dict(self) -> dict[str, int | float | bool]:
        return {
            "min_full_overlap_tokens": self.min_full_overlap_tokens,
            "min_full_source_recall": self.min_full_source_recall,
            "min_full_candidate_precision": self.min_full_candidate_precision,
            "min_full_order_similarity": self.min_full_order_similarity,
            "min_containment_overlap_tokens": self.min_containment_overlap_tokens,
            "min_containment_shorter_coverage": (self.min_containment_shorter_coverage),
            "min_containment_order_similarity": (self.min_containment_order_similarity),
            "allow_command_conflicts": self.allow_command_conflicts,
            "accept_containment_between_full_anchors": (
                self.accept_containment_between_full_anchors
            ),
            "alternative_limit": self.alternative_limit,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EvidenceV2Settings":
        """Parse a complete settings payload; partial profiles are ambiguous."""

        expected = {item.name for item in fields(cls)}
        actual = set(payload)
        missing = expected - actual
        unknown = actual - expected
        if missing or unknown:
            details = []
            if missing:
                details.append(f"missing: {', '.join(sorted(missing))}")
            if unknown:
                details.append(f"unknown: {', '.join(sorted(unknown))}")
            raise ValueError(
                "Invalid EvidenceV2Settings payload (" + "; ".join(details) + ")"
            )
        return cls(**payload)

    @property
    def settings_hash(self) -> str:
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class EvidenceV2PolicyProfile:
    """Complete, versioned admission semantics for one experimental policy."""

    profile_id: str
    settings: EvidenceV2Settings
    algorithm_version: str = EVIDENCE_V2_ALGORITHM_VERSION
    normalization_profile_id: str = EVIDENCE_V2_NORMALIZATION_PROFILE_ID
    primary_eligible_tiers: tuple[EvidenceTier, ...] = ("exact", "full_body")
    reorder_eligible_tiers: tuple[EvidenceTier, ...] = ("exact", "full_body")
    index_eligible_tiers: tuple[EvidenceTier, ...] = ("exact", "full_body")
    confirmed_tiers: tuple[EvidenceTier, ...] = ("exact", "full_body")
    confirm_command_conflicts: bool = False
    legacy_seed_enabled: bool = False
    reorder_recovery_enabled: bool = True
    reciprocal_best_required: bool = True
    retain_rank_one_suggestion: bool = False
    ambiguity_behavior: AmbiguityBehavior = "reject_identity"

    def __post_init__(self) -> None:
        if not self.profile_id or self.profile_id.strip() != self.profile_id:
            raise ValueError("profile_id must be a non-empty stable identifier")
        if self.algorithm_version != EVIDENCE_V2_ALGORITHM_VERSION:
            raise ValueError(
                f"unknown evidence-V2 algorithm version: {self.algorithm_version}"
            )
        if self.normalization_profile_id != EVIDENCE_V2_NORMALIZATION_PROFILE_ID:
            raise ValueError(
                "unknown evidence-V2 normalization profile: "
                f"{self.normalization_profile_id}"
            )
        valid_tiers = {"exact", "full_body", "contained", "weak", "none"}
        for name in (
            "primary_eligible_tiers",
            "reorder_eligible_tiers",
            "index_eligible_tiers",
            "confirmed_tiers",
        ):
            values = getattr(self, name)
            if not values or len(values) != len(set(values)):
                raise ValueError(f"{name} must contain unique evidence tiers")
            unknown = set(values) - valid_tiers
            if unknown:
                raise ValueError(f"{name} contains unknown tiers: {sorted(unknown)}")
        if not set(self.confirmed_tiers).issubset(self.index_eligible_tiers):
            raise ValueError("confirmed_tiers must be a subset of index_eligible_tiers")
        if self.ambiguity_behavior not in {"reject_identity", "retain_suggestion"}:
            raise ValueError(f"unknown ambiguity behavior: {self.ambiguity_behavior}")

    @property
    def settings_hash(self) -> str:
        return self.settings.settings_hash

    @property
    def semantic_hash(self) -> str:
        payload = self.to_dict(include_hashes=False)
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self, *, include_hashes: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "profile_id": self.profile_id,
            "algorithm_version": self.algorithm_version,
            "normalization_profile_id": self.normalization_profile_id,
            "settings": self.settings.to_dict(),
            "primary_assignment": {
                "method": "global_monotonic_dynamic_program",
                "eligible_tiers": list(self.primary_eligible_tiers),
                "legacy_seed_enabled": self.legacy_seed_enabled,
            },
            "reorder_recovery": {
                "enabled": self.reorder_recovery_enabled,
                "method": "reciprocal_best",
                "eligible_tiers": list(self.reorder_eligible_tiers),
                "reciprocal_best_required": self.reciprocal_best_required,
            },
            "admission": {
                "index_eligible_tiers": list(self.index_eligible_tiers),
                "confirmed_tiers": list(self.confirmed_tiers),
                "confirm_command_conflicts": self.confirm_command_conflicts,
                "retain_rank_one_suggestion": self.retain_rank_one_suggestion,
                "ambiguity_behavior": self.ambiguity_behavior,
            },
        }
        if include_hashes:
            payload["settings_sha256"] = self.settings_hash
            payload["semantic_sha256"] = self.semantic_hash
        return payload


EVIDENCE_V2_BASELINE_PROFILE = EvidenceV2PolicyProfile(
    profile_id=EVIDENCE_V2_POLICY_ID,
    settings=EvidenceV2Settings(),
)


def recall_policy_profiles() -> tuple[EvidenceV2PolicyProfile, ...]:
    """Return a bounded, hypothesis-led policy family in deterministic order."""

    return (
        EVIDENCE_V2_BASELINE_PROFILE,
        EvidenceV2PolicyProfile(
            profile_id="evidence-v2-relaxed-full-body",
            settings=EvidenceV2Settings(
                min_full_overlap_tokens=2,
                min_full_source_recall=0.65,
                min_full_candidate_precision=0.55,
                min_full_order_similarity=0.55,
                min_containment_overlap_tokens=2,
                min_containment_shorter_coverage=0.75,
                min_containment_order_similarity=0.40,
                allow_command_conflicts=False,
                accept_containment_between_full_anchors=False,
                alternative_limit=5,
            ),
        ),
        EvidenceV2PolicyProfile(
            profile_id="evidence-v2-rank1-suggestions",
            settings=EvidenceV2Settings(),
            index_eligible_tiers=("exact", "full_body", "contained", "weak"),
            retain_rank_one_suggestion=True,
            ambiguity_behavior="retain_suggestion",
        ),
        EvidenceV2PolicyProfile(
            profile_id="evidence-v2-command-conflict-review",
            settings=EvidenceV2Settings(allow_command_conflicts=True),
            index_eligible_tiers=("exact", "full_body"),
            confirmed_tiers=("exact", "full_body"),
            retain_rank_one_suggestion=True,
        ),
        EvidenceV2PolicyProfile(
            profile_id="evidence-v2-contained-recovery",
            settings=EvidenceV2Settings(accept_containment_between_full_anchors=True),
            primary_eligible_tiers=("exact", "full_body", "contained"),
            reorder_eligible_tiers=("exact", "full_body", "contained"),
            index_eligible_tiers=("exact", "full_body", "contained"),
            confirmed_tiers=("exact", "full_body"),
            retain_rank_one_suggestion=True,
            ambiguity_behavior="retain_suggestion",
        ),
        EvidenceV2PolicyProfile(
            profile_id="evidence-v2-source-best-contained-recovery",
            settings=EvidenceV2Settings(),
            reorder_eligible_tiers=("exact", "full_body", "contained"),
            index_eligible_tiers=("exact", "full_body", "contained"),
            confirmed_tiers=("exact", "full_body"),
            reciprocal_best_required=False,
            retain_rank_one_suggestion=True,
        ),
        EvidenceV2PolicyProfile(
            profile_id=RECALL_FIRST_2026_POLICY_ID,
            settings=EvidenceV2Settings(allow_command_conflicts=True),
            index_eligible_tiers=("exact", "full_body", "contained", "weak"),
            confirmed_tiers=("exact", "full_body"),
            confirm_command_conflicts=False,
            legacy_seed_enabled=True,
            retain_rank_one_suggestion=True,
            ambiguity_behavior="retain_suggestion",
        ),
    )


def policy_profile_by_id(profile_id: str) -> EvidenceV2PolicyProfile:
    profiles = {profile.profile_id: profile for profile in recall_policy_profiles()}
    try:
        return profiles[profile_id]
    except KeyError as exc:
        raise ValueError(f"Unknown evidence-V2 policy profile: {profile_id}") from exc


@dataclass(frozen=True, slots=True)
class V2TokenEvidence:
    """Reconciled linear-time multiset counts used by the V2 policy.

    This deliberately differs from shared ``TokenEvidence``, whose ordered LCS
    and edit decomposition are quadratic. V2 evaluates every source/candidate
    pair and therefore retains only the linear multiset primitive it consumes.
    """

    source_token_count: int
    candidate_token_count: int
    multiset_overlap_count: int

    def __post_init__(self) -> None:
        counts = (
            self.source_token_count,
            self.candidate_token_count,
            self.multiset_overlap_count,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in counts
        ):
            raise ValueError("V2 token counts must be non-negative integers")
        if self.multiset_overlap_count > min(
            self.source_token_count,
            self.candidate_token_count,
        ):
            raise ValueError("V2 multiset overlap cannot exceed either token count")

    @property
    def source_recall(self) -> float:
        return (
            self.multiset_overlap_count / self.source_token_count
            if self.source_token_count
            else 1.0
        )

    @property
    def candidate_precision(self) -> float:
        return (
            self.multiset_overlap_count / self.candidate_token_count
            if self.candidate_token_count
            else 1.0
        )

    def as_primitives(self) -> dict[str, int | float]:
        return {
            "source_token_count": self.source_token_count,
            "candidate_token_count": self.candidate_token_count,
            "multiset_overlap_count": self.multiset_overlap_count,
            "source_recall": self.source_recall,
            "candidate_precision": self.candidate_precision,
        }


@dataclass(frozen=True, slots=True)
class StatementPairEvidence:
    """Content comparison only; candidate placement belongs to its report."""

    type_agreement: TypeAgreementAxis
    normalized_equal: bool
    exact_safe: bool
    source_lossy_commands: tuple[str, ...]
    candidate_lossy_commands: tuple[str, ...]
    source_unknown_commands: tuple[str, ...]
    candidate_unknown_commands: tuple[str, ...]
    unresolved_unknown_command_difference: bool
    conflicting_command_evidence: bool
    token_evidence: V2TokenEvidence
    whole_string_order_similarity: float
    containment_direction: ContainmentDirection
    shared_prefix_token_count: int
    shared_suffix_token_count: int
    failed_gates: tuple[str, ...]
    tier: EvidenceTier
    reason: str

    @property
    def shorter_side_coverage(self) -> float:
        shorter = min(
            self.token_evidence.source_token_count,
            self.token_evidence.candidate_token_count,
        )
        return self.token_evidence.multiset_overlap_count / shorter if shorter else 0.0

    @property
    def missing_source_token_count(self) -> int:
        return (
            self.token_evidence.source_token_count
            - self.token_evidence.multiset_overlap_count
        )

    @property
    def candidate_excess_token_count(self) -> int:
        return (
            self.token_evidence.candidate_token_count
            - self.token_evidence.multiset_overlap_count
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type_agreement": self.type_agreement,
            "command_safety": {
                "normalized_equal": self.normalized_equal,
                "exact_safe": self.exact_safe,
                "source_lossy_commands": list(self.source_lossy_commands),
                "candidate_lossy_commands": list(self.candidate_lossy_commands),
                "source_unknown_commands": list(self.source_unknown_commands),
                "candidate_unknown_commands": list(self.candidate_unknown_commands),
                "unresolved_unknown_command_difference": (
                    self.unresolved_unknown_command_difference
                ),
                "conflicting_command_evidence": self.conflicting_command_evidence,
            },
            "token_evidence": self.token_evidence.as_primitives(),
            "whole_string_order_similarity": round(
                self.whole_string_order_similarity, 6
            ),
            "missing_source_token_count": self.missing_source_token_count,
            "candidate_excess_token_count": self.candidate_excess_token_count,
            "containment_direction": self.containment_direction,
            "shorter_side_coverage": round(self.shorter_side_coverage, 6),
            "shared_prefix_token_count": self.shared_prefix_token_count,
            "shared_suffix_token_count": self.shared_suffix_token_count,
            "failed_gates": list(self.failed_gates),
            "tier": self.tier,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class V2CandidateReport:
    global_index: int
    part_file: str
    part_number: int
    index_in_part: int
    type: str
    excerpt: str
    evidence: StatementPairEvidence
    consumed_by_gold_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_index": self.global_index,
            "part_file": self.part_file,
            "part_number": self.part_number,
            "index_in_part": self.index_in_part,
            "type": self.type,
            "excerpt": self.excerpt,
            "consumed_by_gold_index": self.consumed_by_gold_index,
            "evidence": self.evidence.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class V2MatchResult:
    """One statement decision with independent categorical and boundary axes.

    ``decision_status`` answers how the matcher concluded, while ``identity``
    describes the evidence class. ``accepted`` remains a derived compatibility
    view of whether an identity was selected; retention and confirmation stay
    separate stored boundaries.
    """

    gold_index: int
    gold_type: str
    gold_label: str | None
    gold_line_number: int | None
    gold_excerpt: str
    decision_status: DecisionStatus
    index_eligible: bool
    identity_selected: bool
    identity_confirmed: bool
    identity: IdentityAxis
    completeness: CompletenessAxis
    type_agreement: TypeAgreementAxis
    acceptance_reason: str
    recovery_phase: RecoveryPhase
    best_candidate: V2CandidateReport | None
    alternatives: tuple[V2CandidateReport, ...]
    reference_comparison: ReferenceStatementDiff | None = None

    def __post_init__(self) -> None:
        if self.identity_confirmed and not self.identity_selected:
            raise ValueError("a confirmed identity must also be selected")
        if self.identity_confirmed and not self.index_eligible:
            raise ValueError("a confirmed identity must also be index eligible")
        if (
            self.identity_selected or self.index_eligible
        ) and self.best_candidate is None:
            raise ValueError("selected or retained evidence requires a best candidate")
        candidate_ids = [
            item.global_index
            for item in (self.best_candidate, *self.alternatives)
            if item is not None
        ]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("best candidate and alternatives must be unique")

    @property
    def accepted(self) -> bool:
        return self.identity_selected

    @property
    def suggestion_only(self) -> bool:
        return self.index_eligible and not self.identity_confirmed

    @property
    def no_candidate(self) -> bool:
        return self.best_candidate is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "gold_index": self.gold_index,
            "gold_type": self.gold_type,
            "gold_label": self.gold_label,
            "gold_line_number": self.gold_line_number,
            "gold_excerpt": self.gold_excerpt,
            "decision_status": self.decision_status,
            "accepted": self.accepted,
            "index_eligible": self.index_eligible,
            "identity_selected": self.identity_selected,
            "identity_confirmed": self.identity_confirmed,
            "suggestion_only": self.suggestion_only,
            "no_candidate": self.no_candidate,
            "identity": self.identity,
            "completeness": self.completeness,
            "type_agreement": self.type_agreement,
            "acceptance_reason": self.acceptance_reason,
            "recovery_phase": self.recovery_phase,
            "best_candidate": self.best_candidate.to_dict()
            if self.best_candidate
            else None,
            "alternatives": [item.to_dict() for item in self.alternatives],
            "reference_comparison": self.reference_comparison.to_dict()
            if self.reference_comparison
            else None,
        }


@dataclass(frozen=True, slots=True)
class _PreparedStatement:
    body: StatementBodyKey
    tokens: tuple[str, ...]
    token_counts: Counter[str]


@dataclass(frozen=True, slots=True)
class _AlignmentState:
    # Lexicographic objective: full-body identities, exact identities, full-body
    # equivalents, contained rows, content evidence, boundary support, proximity.
    score: tuple[int, int, int, int, int, int, int]
    pairs: tuple[tuple[int, int], ...]


_ZERO_STATE = _AlignmentState((0, 0, 0, 0, 0, 0, 0), ())


def _candidate_order_key(candidate: Candidate) -> tuple[int, str, int, int]:
    return (
        candidate.part_number,
        candidate.part_file,
        candidate.index_in_part,
        candidate.global_index,
    )


def _prepared(text: str) -> _PreparedStatement:
    aliased = text
    for unicode_value, latex_value in _UNICODE_MATH_ALIASES.items():
        aliased = aliased.replace(unicode_value, latex_value)
    body = analyze_statement_text(aliased)
    tokens = tuple(body.text.split())
    return _PreparedStatement(
        body=body,
        tokens=tokens,
        token_counts=Counter(tokens),
    )


def _conflicting_commands(left: StatementBodyKey, right: StatementBodyKey) -> bool:
    left_structural = Counter(
        item for item in left.lossy_commands if item in _STRUCTURAL_LOSSY_COMMANDS
    )
    right_structural = Counter(
        item for item in right.lossy_commands if item in _STRUCTURAL_LOSSY_COMMANDS
    )
    if left_structural != right_structural:
        return True

    # When erasure makes the bodies equal, unequal unknown-command evidence is
    # the only surviving sign that a mathematical symbol may have disappeared.
    if left.text == right.text and Counter(left.unknown_commands) != Counter(
        right.unknown_commands
    ):
        return True

    # Otherwise a shared macro name is evidence that both sides retained the
    # same uninterpreted symbol; disjoint names remain unsafe.
    left_unknown = set(left.unknown_commands)
    right_unknown = set(right.unknown_commands)
    return bool(
        left_unknown and right_unknown and left_unknown.isdisjoint(right_unknown)
    )


def _common_prefix(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    count = 0
    for source, candidate in zip(left, right, strict=False):
        if source != candidate:
            break
        count += 1
    return count


def _common_suffix(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    return _common_prefix(tuple(reversed(left)), tuple(reversed(right)))


def _containment_direction(
    source: _PreparedStatement,
    candidate: _PreparedStatement,
) -> ContainmentDirection:
    if source.body.text == candidate.body.text:
        return "equal"
    if source.body.text and source.body.text in candidate.body.text:
        return "candidate_contains_source"
    if candidate.body.text and candidate.body.text in source.body.text:
        return "source_contains_candidate"
    return "neither"


def compare_statement_pair_v2(
    source: GoldStatement,
    candidate: Candidate,
    settings: EvidenceV2Settings = EvidenceV2Settings(),
) -> StatementPairEvidence:
    """Compute all V2 pair evidence and one named eligibility tier."""

    return _compare_prepared_statement_pair_v2(
        source,
        candidate,
        _prepared(source.content_raw),
        _prepared(candidate.statement_raw),
        settings,
    )


def _compare_prepared_statement_pair_v2(
    source: GoldStatement,
    candidate: Candidate,
    source_prepared: _PreparedStatement,
    candidate_prepared: _PreparedStatement,
    settings: EvidenceV2Settings,
) -> StatementPairEvidence:
    overlap = sum(
        (source_prepared.token_counts & candidate_prepared.token_counts).values()
    )
    source_count = len(source_prepared.tokens)
    candidate_count = len(candidate_prepared.tokens)
    token_evidence = V2TokenEvidence(
        source_token_count=source_count,
        candidate_token_count=candidate_count,
        multiset_overlap_count=overlap,
    )
    order_similarity = (
        float(fuzz.ratio(source_prepared.body.text, candidate_prepared.body.text))
        / 100.0
        if source_prepared.body.text or candidate_prepared.body.text
        else 1.0
    )
    normalized_equal = source_prepared.body.text == candidate_prepared.body.text
    exact_safe = (
        source_prepared.body.exact_key is not None
        and source_prepared.body.exact_key == candidate_prepared.body.exact_key
    )
    conflicting = _conflicting_commands(
        source_prepared.body,
        candidate_prepared.body,
    )
    unresolved_unknown_difference = Counter(
        source_prepared.body.unknown_commands
    ) != Counter(candidate_prepared.body.unknown_commands)
    containment_direction = _containment_direction(
        source_prepared,
        candidate_prepared,
    )
    shorter_count = min(
        token_evidence.source_token_count,
        token_evidence.candidate_token_count,
    )
    shorter_coverage = (
        token_evidence.multiset_overlap_count / shorter_count if shorter_count else 0.0
    )
    failed_gates: list[str] = []
    if conflicting:
        failed_gates.append("command_conflict")
    if token_evidence.multiset_overlap_count < settings.min_full_overlap_tokens:
        failed_gates.append("full_min_overlap_tokens")
    if token_evidence.source_recall < settings.min_full_source_recall:
        failed_gates.append("full_min_source_recall")
    if token_evidence.candidate_precision < settings.min_full_candidate_precision:
        failed_gates.append("full_min_candidate_precision")
    if order_similarity < settings.min_full_order_similarity:
        failed_gates.append("full_min_order_similarity")
    if token_evidence.multiset_overlap_count < settings.min_containment_overlap_tokens:
        failed_gates.append("containment_min_overlap_tokens")
    if shorter_coverage < settings.min_containment_shorter_coverage:
        failed_gates.append("containment_min_shorter_coverage")
    if order_similarity < settings.min_containment_order_similarity:
        failed_gates.append("containment_min_order_similarity")
    if containment_direction == "neither":
        failed_gates.append("containment_direction")

    if exact_safe:
        tier: EvidenceTier = "exact"
        reason = "normalized_exact_safe"
    elif (
        (not conflicting or settings.allow_command_conflicts)
        and token_evidence.multiset_overlap_count >= settings.min_full_overlap_tokens
        and token_evidence.source_recall >= settings.min_full_source_recall
        and token_evidence.candidate_precision >= settings.min_full_candidate_precision
        and order_similarity >= settings.min_full_order_similarity
    ):
        tier = "full_body"
        reason = (
            "normalized_equal_with_command_loss"
            if normalized_equal
            else "bidirectional_coverage_and_order"
        )
    elif (
        (not conflicting or settings.allow_command_conflicts)
        and token_evidence.multiset_overlap_count
        >= settings.min_containment_overlap_tokens
        and shorter_coverage >= settings.min_containment_shorter_coverage
        and order_similarity >= settings.min_containment_order_similarity
        and containment_direction != "neither"
    ):
        tier = "contained"
        reason = "shorter_body_containment_or_truncation"
    elif token_evidence.multiset_overlap_count:
        tier = "weak"
        reason = (
            "conflicting_command_evidence"
            if conflicting
            else "below_identity_evidence_floor"
        )
    else:
        tier = "none"
        reason = "no_shared_normalized_tokens"

    return StatementPairEvidence(
        type_agreement=classify_statement_type_agreement(
            source.raw_statement_type,
            candidate.raw_statement_type,
        ),
        normalized_equal=normalized_equal,
        exact_safe=exact_safe,
        source_lossy_commands=source_prepared.body.lossy_commands,
        candidate_lossy_commands=candidate_prepared.body.lossy_commands,
        source_unknown_commands=source_prepared.body.unknown_commands,
        candidate_unknown_commands=candidate_prepared.body.unknown_commands,
        unresolved_unknown_command_difference=unresolved_unknown_difference,
        conflicting_command_evidence=conflicting,
        token_evidence=token_evidence,
        whole_string_order_similarity=order_similarity,
        containment_direction=containment_direction,
        shared_prefix_token_count=_common_prefix(
            source_prepared.tokens,
            candidate_prepared.tokens,
        ),
        shared_suffix_token_count=_common_suffix(
            source_prepared.tokens,
            candidate_prepared.tokens,
        ),
        failed_gates=tuple(failed_gates),
        tier=tier,
        reason=reason,
    )


def _edge_score(
    evidence: StatementPairEvidence,
    *,
    source_position: int,
    candidate_position: int,
    source_total: int,
    candidate_total: int,
) -> tuple[int, int, int, int, int, int, int]:
    full_identity = int(evidence.tier in {"exact", "full_body"})
    exact = int(evidence.tier == "exact")
    full_body = int(evidence.tier == "full_body")
    contained = int(evidence.tier == "contained")
    content = round(
        (
            evidence.token_evidence.source_recall
            + evidence.token_evidence.candidate_precision
            + evidence.whole_string_order_similarity
        )
        * 10_000
    )
    boundary = evidence.shared_prefix_token_count + evidence.shared_suffix_token_count
    source_fraction = source_position / max(1, source_total - 1)
    candidate_fraction = candidate_position / max(1, candidate_total - 1)
    displacement = round(abs(source_fraction - candidate_fraction) * 10_000)
    return (
        full_identity,
        exact,
        full_body,
        contained,
        content,
        boundary,
        -displacement,
    )


def _add_score(
    left: tuple[int, ...], right: tuple[int, ...]
) -> tuple[int, int, int, int, int, int, int]:
    return tuple(a + b for a, b in zip(left, right, strict=True))  # type: ignore[return-value]


def _better_state(left: _AlignmentState, right: _AlignmentState) -> _AlignmentState:
    if left.score != right.score:
        return left if left.score > right.score else right
    return left if left.pairs <= right.pairs else right


def _primary_monotonic_alignment(
    evidence: list[list[StatementPairEvidence]],
    *,
    eligible_tiers: frozenset[EvidenceTier] = frozenset({"exact", "full_body"}),
) -> tuple[tuple[int, int], ...]:
    source_total = len(evidence)
    candidate_total = len(evidence[0]) if evidence else 0
    table = [
        [_ZERO_STATE for _ in range(candidate_total + 1)]
        for _ in range(source_total + 1)
    ]
    for source_position in range(1, source_total + 1):
        for candidate_position in range(1, candidate_total + 1):
            state = _better_state(
                table[source_position - 1][candidate_position],
                table[source_position][candidate_position - 1],
            )
            pair = evidence[source_position - 1][candidate_position - 1]
            if pair.tier in eligible_tiers:
                previous = table[source_position - 1][candidate_position - 1]
                matched = _AlignmentState(
                    score=_add_score(
                        previous.score,
                        _edge_score(
                            pair,
                            source_position=source_position - 1,
                            candidate_position=candidate_position - 1,
                            source_total=source_total,
                            candidate_total=candidate_total,
                        ),
                    ),
                    pairs=previous.pairs
                    + ((source_position - 1, candidate_position - 1),),
                )
                state = _better_state(state, matched)
            table[source_position][candidate_position] = state
    return table[source_total][candidate_total].pairs


def _evidence_rank(
    evidence: StatementPairEvidence,
    *,
    candidate: Candidate | None = None,
) -> tuple[object, ...]:
    tier_rank = {"exact": 4, "full_body": 3, "contained": 2, "weak": 1, "none": 0}
    content_rank: tuple[object, ...] = (
        tier_rank[evidence.tier],
        evidence.token_evidence.source_recall,
        evidence.token_evidence.candidate_precision,
        evidence.whole_string_order_similarity,
        evidence.shared_prefix_token_count + evidence.shared_suffix_token_count,
    )
    if candidate is None:
        return content_rank
    return content_rank + (
        -candidate.part_number,
        candidate.part_file,
        -candidate.index_in_part,
        -candidate.global_index,
    )


def _same_evidence_rank(
    left: StatementPairEvidence,
    right: StatementPairEvidence,
) -> bool:
    return (
        left.tier == right.tier
        and left.token_evidence.source_recall == right.token_evidence.source_recall
        and left.token_evidence.candidate_precision
        == right.token_evidence.candidate_precision
        and left.whole_string_order_similarity == right.whole_string_order_similarity
        and left.shared_prefix_token_count == right.shared_prefix_token_count
        and left.shared_suffix_token_count == right.shared_suffix_token_count
    )


def _reorder_recovery(
    evidence: list[list[StatementPairEvidence]],
    selected: dict[int, tuple[int, RecoveryPhase]],
    *,
    candidates: list[Candidate],
    eligible_tiers: frozenset[EvidenceTier] = frozenset({"exact", "full_body"}),
    reciprocal_best_required: bool = True,
) -> None:
    """Recover reordered reciprocal-best edges with the same tier/evidence rank."""

    used_candidates = {candidate for candidate, _phase in selected.values()}
    remaining_sources = {
        index for index in range(len(evidence)) if index not in selected
    }
    remaining_candidates = {
        index
        for index in range(len(evidence[0]) if evidence else 0)
        if index not in used_candidates
    }
    while remaining_sources and remaining_candidates:
        source_best: dict[int, int] = {}
        source_tied: set[int] = set()
        for source in sorted(remaining_sources):
            ranked = sorted(
                (
                    candidate
                    for candidate in remaining_candidates
                    if evidence[source][candidate].tier in eligible_tiers
                ),
                key=lambda candidate: _evidence_rank(
                    evidence[source][candidate], candidate=candidates[candidate]
                ),
                reverse=True,
            )
            if not ranked:
                continue
            source_best[source] = ranked[0]
            if len(ranked) > 1 and _same_evidence_rank(
                evidence[source][ranked[0]],
                evidence[source][ranked[1]],
            ):
                source_tied.add(source)

        candidate_best: dict[int, int] = {}
        candidate_tied: set[int] = set()
        for candidate in sorted(remaining_candidates):
            ranked = sorted(
                (
                    source
                    for source in remaining_sources
                    if evidence[source][candidate].tier in eligible_tiers
                ),
                key=lambda source: _evidence_rank(
                    evidence[source][candidate], candidate=candidates[candidate]
                ),
                reverse=True,
            )
            if not ranked:
                continue
            candidate_best[candidate] = ranked[0]
            if len(ranked) > 1 and _same_evidence_rank(
                evidence[ranked[0]][candidate],
                evidence[ranked[1]][candidate],
            ):
                candidate_tied.add(candidate)

        if reciprocal_best_required:
            recovered = [
                (source, candidate)
                for source, candidate in source_best.items()
                if source not in source_tied
                and candidate not in candidate_tied
                and candidate_best.get(candidate) == source
            ]
        else:
            claims: dict[int, list[int]] = {}
            for source, candidate in source_best.items():
                if source not in source_tied:
                    claims.setdefault(candidate, []).append(source)
            recovered = []
            for candidate, sources in sorted(claims.items()):
                ranked_sources = sorted(
                    sources,
                    key=lambda source: _evidence_rank(
                        evidence[source][candidate], candidate=candidates[candidate]
                    ),
                    reverse=True,
                )
                if len(ranked_sources) > 1 and _same_evidence_rank(
                    evidence[ranked_sources[0]][candidate],
                    evidence[ranked_sources[1]][candidate],
                ):
                    continue
                recovered.append((ranked_sources[0], candidate))
        if not recovered:
            return
        for source, candidate in sorted(recovered):
            selected[source] = (candidate, "reorder_recovery")
            remaining_sources.remove(source)
            remaining_candidates.remove(candidate)


def _candidate_report(
    candidate: Candidate,
    evidence: StatementPairEvidence,
    *,
    consumed_by_gold_index: int | None = None,
) -> V2CandidateReport:
    return V2CandidateReport(
        global_index=candidate.global_index,
        part_file=candidate.part_file,
        part_number=candidate.part_number,
        index_in_part=candidate.index_in_part,
        type=candidate.statement_type,
        excerpt=clip_text(candidate.statement_raw),
        evidence=evidence,
        consumed_by_gold_index=consumed_by_gold_index,
    )


def _completeness(evidence: StatementPairEvidence) -> CompletenessAxis:
    if (
        not evidence.unresolved_unknown_command_difference
        and evidence.token_evidence.source_recall >= 0.95
        and evidence.token_evidence.candidate_precision >= 0.95
    ):
        return "complete"
    if evidence.containment_direction == "candidate_contains_source":
        return "source_truncated"
    if evidence.containment_direction == "source_contains_candidate":
        return "candidate_truncated"
    if (
        evidence.token_evidence.source_recall
        < evidence.token_evidence.candidate_precision
    ):
        return "candidate_truncated"
    if (
        evidence.token_evidence.candidate_precision
        < evidence.token_evidence.source_recall
    ):
        return "source_truncated"
    return "uncertain"


def _identity_for_tier(tier: EvidenceTier) -> IdentityAxis:
    return {
        "exact": "exact",
        "full_body": "full_body",
        "contained": "contained_or_truncated",
        "weak": "weak",
        "none": "none",
    }[tier]  # type: ignore[return-value]


def _status_for_tier(tier: EvidenceTier, phase: RecoveryPhase) -> DecisionStatus:
    if phase == "legacy_seed":
        return "legacy_seeded"
    if phase == "reorder_recovery":
        return "recovered_reordered"
    return {
        "exact": "normalized_exact",
        "full_body": "full_body_equivalent",
        "contained": "contained_or_truncated",
    }[tier]  # type: ignore[return-value]


def _identity_tie_is_ambiguous(
    *,
    source_body_key: str,
    chosen: StatementPairEvidence,
    row: list[StatementPairEvidence],
    source_body_counts: Counter[str],
) -> bool:
    if chosen.tier not in {"exact", "full_body", "contained"}:
        return False
    tied = [item for item in row if _same_evidence_rank(chosen, item)]
    return len(tied) > source_body_counts[source_body_key]


def _add_anchored_containment(
    evidence: list[list[StatementPairEvidence]],
    selected: dict[int, tuple[int, RecoveryPhase]],
    settings: EvidenceV2Settings,
) -> None:
    """Add lower-tier containment only inside consecutive primary anchors.

    Exact/full-body primary alignment and reorder recovery run first, so a
    containment edge can never consume an endpoint needed by stronger identity.
    """

    if not settings.accept_containment_between_full_anchors:
        return
    anchors = sorted(
        (source, candidate)
        for source, (candidate, phase) in selected.items()
        if phase == "primary_monotonic"
        and evidence[source][candidate].tier in {"exact", "full_body"}
    )
    used_candidates = {candidate for candidate, _phase in selected.values()}
    for (left_source, left_candidate), (right_source, right_candidate) in zip(
        anchors,
        anchors[1:],
        strict=False,
    ):
        source_positions = [
            source
            for source in range(left_source + 1, right_source)
            if source not in selected
        ]
        candidate_positions = [
            candidate
            for candidate in range(left_candidate + 1, right_candidate)
            if candidate not in used_candidates
        ]
        if not source_positions or not candidate_positions:
            continue
        local_evidence = [
            [evidence[source][candidate] for candidate in candidate_positions]
            for source in source_positions
        ]
        for local_source, local_candidate in _primary_monotonic_alignment(
            local_evidence,
            eligible_tiers=frozenset({"contained"}),
        ):
            source = source_positions[local_source]
            candidate = candidate_positions[local_candidate]
            selected[source] = (candidate, "primary_monotonic")
            used_candidates.add(candidate)


def _can_insert_monotonic_pair(
    source_position: int,
    candidate_position: int,
    selected: dict[int, tuple[int, RecoveryPhase]],
) -> bool:
    return all(
        (existing_source < source_position and existing_candidate < candidate_position)
        or (
            existing_source > source_position
            and existing_candidate > candidate_position
        )
        for existing_source, (existing_candidate, _phase) in selected.items()
    )


def _seed_with_legacy_assignments(
    *,
    gold: list[GoldStatement],
    candidates: list[Candidate],
    v2_selected: dict[int, tuple[int, RecoveryPhase]],
) -> dict[int, tuple[int, RecoveryPhase]]:
    """Preserve frozen legacy identities, then add monotonic V2 recoveries."""

    from .match import compare_paper
    from .types import ThresholdConfig

    legacy = compare_paper(
        gold,
        candidates,
        ThresholdConfig.from_preset("balanced"),
        lookahead=120,
        selection="earliest_acceptable",
        reorder_recovery_enabled=False,
        accept_covered=False,
        include_diagnostics=True,
    )
    source_position = {
        item.index: index
        for index, item in enumerate(sorted(gold, key=lambda item: item.index))
    }
    candidate_position = {
        item.global_index: index
        for index, item in enumerate(sorted(candidates, key=_candidate_order_key))
    }
    selected: dict[int, tuple[int, RecoveryPhase]] = {}
    used_candidates: set[int] = set()
    for match in legacy:
        if match.result not in {"matched", "covered"}:
            continue
        candidate = match.best_same_type_candidate
        if candidate is None:
            continue
        source = source_position[match.gold_index]
        candidate_index = candidate_position[candidate.global_index]
        if candidate_index in used_candidates:
            raise ValueError("legacy seed reused a candidate identity")
        selected[source] = (candidate_index, "legacy_seed")
        used_candidates.add(candidate_index)
    for source, (candidate, phase) in sorted(v2_selected.items()):
        if source in selected or candidate in used_candidates:
            continue
        if not _can_insert_monotonic_pair(source, candidate, selected):
            continue
        selected[source] = (candidate, phase)
        used_candidates.add(candidate)
    return selected


def _profile_for_run(
    *,
    settings: EvidenceV2Settings | None,
    profile: EvidenceV2PolicyProfile | None,
) -> EvidenceV2PolicyProfile:
    if profile is not None:
        if settings is not None and settings != profile.settings:
            raise ValueError("settings must match the supplied policy profile")
        return profile
    if settings is None or settings == EVIDENCE_V2_BASELINE_PROFILE.settings:
        return EVIDENCE_V2_BASELINE_PROFILE
    return EvidenceV2PolicyProfile(
        profile_id=f"evidence-v2-custom-{settings.settings_hash[:12]}",
        settings=settings,
    )


def compare_paper_v2(
    gold_statements: list[GoldStatement],
    candidates: list[Candidate],
    *,
    settings: EvidenceV2Settings | None = None,
    profile: EvidenceV2PolicyProfile | None = None,
) -> list[V2MatchResult]:
    """Run V2 using one complete active policy profile.

    ``settings`` remains a compatibility input for callers that have not yet
    adopted named profiles. It is converted to a complete profile before any
    matching behavior executes.
    """

    active_profile = _profile_for_run(settings=settings, profile=profile)
    settings = active_profile.settings
    ordered_gold = sorted(gold_statements, key=lambda item: item.index)
    ordered_candidates = sorted(candidates, key=_candidate_order_key)
    prepared_gold = [_prepared(source.content_raw) for source in ordered_gold]
    prepared_candidates = [
        _prepared(candidate.statement_raw) for candidate in ordered_candidates
    ]
    evidence = [
        [
            _compare_prepared_statement_pair_v2(
                source,
                candidate,
                prepared_gold[source_position],
                prepared_candidates[candidate_position],
                settings,
            )
            for candidate_position, candidate in enumerate(ordered_candidates)
        ]
        for source_position, source in enumerate(ordered_gold)
    ]
    selected: dict[int, tuple[int, RecoveryPhase]] = {
        source: (candidate, "primary_monotonic")
        for source, candidate in _primary_monotonic_alignment(
            evidence,
            eligible_tiers=frozenset(active_profile.primary_eligible_tiers),
        )
    }
    if active_profile.reorder_recovery_enabled:
        _reorder_recovery(
            evidence,
            selected,
            candidates=ordered_candidates,
            eligible_tiers=frozenset(active_profile.reorder_eligible_tiers),
            reciprocal_best_required=active_profile.reciprocal_best_required,
        )
    _add_anchored_containment(evidence, selected, settings)
    if active_profile.legacy_seed_enabled:
        selected = _seed_with_legacy_assignments(
            gold=gold_statements,
            candidates=candidates,
            v2_selected=selected,
        )

    source_body_counts = Counter(item.body.text for item in prepared_gold)
    ambiguous_sources = {
        source_position
        for source_position, (candidate_position, phase) in selected.items()
        if phase != "legacy_seed"
        if _identity_tie_is_ambiguous(
            source_body_key=prepared_gold[source_position].body.text,
            chosen=evidence[source_position][candidate_position],
            row=evidence[source_position],
            source_body_counts=source_body_counts,
        )
    }
    for source_position in ambiguous_sources:
        selected.pop(source_position)
    candidate_owner = {
        candidate_position: ordered_gold[source_position].index
        for source_position, (candidate_position, _phase) in selected.items()
    }
    results: list[V2MatchResult] = []
    for source_position, source in enumerate(ordered_gold):
        ranked_candidate_positions = sorted(
            range(len(ordered_candidates)),
            key=lambda candidate_position: _evidence_rank(
                evidence[source_position][candidate_position],
                candidate=ordered_candidates[candidate_position],
            ),
            reverse=True,
        )
        selected_item = selected.get(source_position)
        chosen_position = selected_item[0] if selected_item else None
        chosen_phase = selected_item[1] if selected_item else "none"
        chosen_evidence = (
            evidence[source_position][chosen_position]
            if chosen_position is not None
            else None
        )
        ambiguous = source_position in ambiguous_sources

        best_position = (
            chosen_position
            if chosen_position is not None
            else ranked_candidate_positions[0]
            if ranked_candidate_positions
            else None
        )
        best_evidence = (
            evidence[source_position][best_position]
            if best_position is not None
            else None
        )
        best_candidate = (
            _candidate_report(
                ordered_candidates[best_position],
                best_evidence,
                consumed_by_gold_index=(
                    candidate_owner.get(best_position)
                    if candidate_owner.get(best_position) != source.index
                    else None
                ),
            )
            if best_position is not None and best_evidence is not None
            else None
        )
        alternatives = tuple(
            _candidate_report(
                ordered_candidates[candidate_position],
                evidence[source_position][candidate_position],
                consumed_by_gold_index=(
                    candidate_owner.get(candidate_position)
                    if candidate_owner.get(candidate_position) != source.index
                    else None
                ),
            )
            for candidate_position in ranked_candidate_positions
            if candidate_position != best_position
        )[: settings.alternative_limit]

        if ambiguous:
            status: DecisionStatus = "ambiguous"
            identity: IdentityAxis = "none"
            completeness: CompletenessAxis = "uncertain"
            type_agreement: TypeAgreementAxis = (
                best_evidence.type_agreement
                if best_evidence is not None
                else "unavailable"
            )
            reason = "equal_identity_evidence_candidates"
        elif chosen_position is not None and chosen_evidence is not None:
            status = _status_for_tier(chosen_evidence.tier, chosen_phase)
            identity = _identity_for_tier(chosen_evidence.tier)
            completeness = _completeness(chosen_evidence)
            type_agreement = chosen_evidence.type_agreement
            reason = chosen_evidence.reason
        elif best_evidence is not None:
            completeness = _completeness(best_evidence)
            type_agreement = best_evidence.type_agreement
            if best_evidence.tier == "contained":
                status = "contained_or_truncated"
                identity = "contained_or_truncated"
                reason = "unanchored_containment_diagnostic"
            elif best_evidence.tier in {"exact", "full_body"}:
                status = "ambiguous"
                identity = "none"
                reason = "eligible_candidate_used_by_stronger_global_alignment"
            else:
                status = "unmatched"
                identity = _identity_for_tier(best_evidence.tier)
                reason = best_evidence.reason
        else:
            status = "unmatched"
            identity = "none"
            completeness = "uncertain"
            type_agreement = "unavailable"
            reason = "no_candidate"

        identity_selected = chosen_position is not None and chosen_evidence is not None
        identity_confirmed = bool(
            identity_selected
            and chosen_evidence is not None
            and chosen_evidence.tier in active_profile.confirmed_tiers
            and (
                active_profile.confirm_command_conflicts
                or not chosen_evidence.conflicting_command_evidence
            )
        )
        selected_is_index_eligible = bool(
            identity_selected
            and chosen_evidence is not None
            and chosen_evidence.tier in active_profile.index_eligible_tiers
        )
        retained_suggestion = bool(
            best_evidence is not None
            and best_evidence.tier in active_profile.index_eligible_tiers
            and (
                active_profile.retain_rank_one_suggestion
                or (
                    ambiguous
                    and active_profile.ambiguity_behavior == "retain_suggestion"
                )
            )
        )
        index_eligible = selected_is_index_eligible or retained_suggestion

        results.append(
            V2MatchResult(
                gold_index=source.index,
                gold_type=source.statement_type,
                gold_label=source.label,
                gold_line_number=source.line_number,
                gold_excerpt=clip_text(source.content_raw),
                decision_status=status,
                index_eligible=index_eligible,
                identity_selected=identity_selected,
                identity_confirmed=identity_confirmed,
                identity=identity,
                completeness=completeness,
                type_agreement=type_agreement,
                acceptance_reason=reason,
                recovery_phase=chosen_phase,
                best_candidate=best_candidate,
                alternatives=alternatives,
            )
        )
    return results


def summarize_v2_matches(
    matches: list[V2MatchResult],
    *,
    output_total: int,
    output_files: int,
    skipped_candidates: int,
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for match in matches:
        counts[f"identity_{match.identity}"] += 1
        counts[f"completeness_{match.completeness}"] += 1
        counts[f"type_agreement_{match.type_agreement}"] += 1
        counts[f"decision_{match.decision_status}"] += 1
        counts[f"recovery_{match.recovery_phase}"] += 1
        counts["accepted_total" if match.accepted else "unaccepted_total"] += 1
        counts[
            "index_eligible_total" if match.index_eligible else "not_retained_total"
        ] += 1
        counts[
            "selected_identity_total"
            if match.identity_selected
            else "not_selected_total"
        ] += 1
        counts[
            "confirmed_identity_total"
            if match.identity_confirmed
            else "not_confirmed_total"
        ] += 1
        counts[
            "suggestion_only_total" if match.suggestion_only else "not_suggestion_total"
        ] += 1
        counts[
            "no_candidate_total" if match.no_candidate else "candidate_available_total"
        ] += 1
    return {
        "gold_total": len(matches),
        "output_total": output_total,
        "output_files": output_files,
        "skipped_candidates": skipped_candidates,
        **dict(sorted(counts.items())),
    }


def render_v2_markdown_report(
    *,
    paper_id: str,
    matches: list[V2MatchResult],
    summary: dict[str, int],
    json_report_path: str,
    profile: EvidenceV2PolicyProfile,
) -> str:
    """Render the V2 axes and evidence without collapsing to a legacy status."""

    lines = [
        f"# Statement verification: {paper_id}",
        "",
        f"- Policy profile: `{profile.profile_id}`",
        f"- Policy semantic hash: `{profile.semantic_hash}`",
        f"- Schema: `{EVIDENCE_V2_SCHEMA_VERSION}`",
        f"- Normalization profile: `{EVIDENCE_V2_NORMALIZATION_PROFILE_ID}`",
        f"- Machine-readable report: `{json_report_path}`",
        "- Primary assignment: global monotonic dynamic program",
        (
            "- Reorder recovery: reciprocal best under the same evidence tiers"
            if profile.reorder_recovery_enabled
            else "- Reorder recovery: disabled"
        ),
        "",
        "## Summary",
        "",
        f"- Gold statements: {summary['gold_total']}",
        f"- Candidate statements: {summary['output_total']}",
        f"- Accepted identities: {summary.get('accepted_total', 0)}",
        f"- Unaccepted identities: {summary.get('unaccepted_total', 0)}",
        f"- Settings: `{profile.settings.to_dict()}`",
        f"- Settings hash: `{profile.settings_hash}`",
        "",
        "## Results",
        "",
        "| Gold | Decision | Accepted | Identity | Completeness | Type agreement | Recovery | Candidate | Reason |",
        "| ---: | --- | :---: | --- | --- | --- | --- | ---: | --- |",
    ]
    for match in matches:
        candidate_index = (
            str(match.best_candidate.global_index) if match.best_candidate else "—"
        )
        lines.append(
            "| "
            + " | ".join(
                (
                    str(match.gold_index),
                    match.decision_status,
                    "yes" if match.accepted else "no",
                    match.identity,
                    match.completeness,
                    match.type_agreement,
                    match.recovery_phase,
                    candidate_index,
                    match.acceptance_reason,
                )
            )
            + " |"
        )

    for match in matches:
        lines.extend(
            [
                "",
                f"### Gold {match.gold_index}",
                "",
                f"- Identity: `{match.identity}`",
                f"- Completeness: `{match.completeness}`",
                f"- Type agreement: `{match.type_agreement}`",
                f"- Decision / reason: `{match.decision_status}` / `{match.acceptance_reason}`",
                f"- Recovery phase: `{match.recovery_phase}`",
            ]
        )
        candidate = match.best_candidate
        if candidate is None:
            lines.append("- Winning evidence: no candidate was available")
        else:
            pair = candidate.evidence
            token = pair.token_evidence
            lines.extend(
                [
                    f"- Best candidate: `{candidate.part_file}` index {candidate.global_index}",
                    (
                        "- Token evidence: "
                        f"overlap {token.multiset_overlap_count}; "
                        f"source recall {token.source_recall:.4f}; "
                        f"candidate precision {token.candidate_precision:.4f}; "
                        f"order similarity {pair.whole_string_order_similarity:.4f}"
                    ),
                    (
                        "- Missing / excess tokens: "
                        f"{pair.missing_source_token_count} / "
                        f"{pair.candidate_excess_token_count}"
                    ),
                    (
                        "- Containment / boundaries: "
                        f"`{pair.containment_direction}`; prefix "
                        f"{pair.shared_prefix_token_count}; suffix "
                        f"{pair.shared_suffix_token_count}"
                    ),
                    (
                        "- Command safety: "
                        f"exact-safe `{pair.exact_safe}`; conflict "
                        f"`{pair.conflicting_command_evidence}`; "
                        f"source lossy `{pair.source_lossy_commands}`; "
                        f"candidate lossy `{pair.candidate_lossy_commands}`; "
                        f"source unknown `{pair.source_unknown_commands}`; "
                        f"candidate unknown `{pair.candidate_unknown_commands}`; "
                        "unresolved unknown difference "
                        f"`{pair.unresolved_unknown_command_difference}`"
                    ),
                ]
            )
        if match.alternatives:
            alternatives = ", ".join(
                f"{item.global_index} ({item.evidence.tier})"
                for item in match.alternatives
            )
            lines.append(f"- Alternatives: {alternatives}")
        else:
            lines.append("- Alternatives: none")
    return "\n".join(lines) + "\n"


def v2_reference_adapter(matches: list[V2MatchResult]) -> list[MatchResult]:
    """Adapt V2 identities only at the legacy reference-analysis boundary."""

    adapted: list[MatchResult] = []
    for match in matches:
        candidate = match.best_candidate
        candidate_report = (
            CandidateReport(
                part_file=candidate.part_file,
                part_number=candidate.part_number,
                index_in_part=candidate.index_in_part,
                global_index=candidate.global_index,
                type=candidate.type,
                excerpt=candidate.excerpt,
                metrics={
                    "token_recall": candidate.evidence.token_evidence.source_recall,
                    "token_precision": (
                        candidate.evidence.token_evidence.candidate_precision
                    ),
                    "ordered_similarity": (
                        candidate.evidence.whole_string_order_similarity
                    ),
                },
            )
            if candidate is not None and match.identity_confirmed
            else None
        )
        if match.identity_confirmed and match.identity == "contained_or_truncated":
            result = "covered"
            quality = "covered"
            coverage = CoverageMetrics(
                token_recall=candidate.evidence.token_evidence.source_recall,
                token_precision=candidate.evidence.token_evidence.candidate_precision,
                accepted_by="evidence_v2_containment",
            )
        elif match.identity_confirmed:
            result = "matched"
            quality = "exact"
            coverage = None
        elif match.identity == "weak":
            result = "truncated_like"
            quality = "none"
            coverage = None
        else:
            result = "missing"
            quality = "none"
            coverage = None
        adapted.append(
            MatchResult(
                gold_index=match.gold_index,
                gold_type=match.gold_type,
                gold_label=match.gold_label,
                gold_line_number=match.gold_line_number,
                gold_excerpt=match.gold_excerpt,
                result=result,  # type: ignore[arg-type]
                reason=f"evidence_v2:{match.acceptance_reason}",
                match_quality=quality,  # type: ignore[arg-type]
                coverage_metrics=coverage,
                recovered_out_of_window=(match.recovery_phase == "reorder_recovery"),
                best_same_type_candidate=candidate_report,
                best_cross_type_candidate=None,
            )
        )
    return adapted


def attach_reference_diffs(
    matches: list[V2MatchResult],
    reference_diffs: dict[int, ReferenceStatementDiff],
) -> list[V2MatchResult]:
    return [
        replace(
            match,
            reference_comparison=reference_diffs.get(match.gold_index),
        )
        for match in matches
    ]


__all__ = [
    "EVIDENCE_V2_ALGORITHM_VERSION",
    "EVIDENCE_V2_BASELINE_PROFILE",
    "EVIDENCE_V2_POLICY_ID",
    "EVIDENCE_V2_NORMALIZATION_PROFILE_ID",
    "EVIDENCE_V2_MARKDOWN_REPORT_NAME",
    "EVIDENCE_V2_REPORT_NAME",
    "EVIDENCE_V2_SCHEMA_VERSION",
    "LEGACY_POLICY_ID",
    "RECALL_FIRST_2026_POLICY_ID",
    "EvidenceV2Settings",
    "EvidenceV2PolicyProfile",
    "StatementPairEvidence",
    "V2MatchResult",
    "V2TokenEvidence",
    "attach_reference_diffs",
    "compare_paper_v2",
    "compare_statement_pair_v2",
    "policy_profile_by_id",
    "recall_policy_profiles",
    "render_v2_markdown_report",
    "summarize_v2_matches",
    "v2_reference_adapter",
]
