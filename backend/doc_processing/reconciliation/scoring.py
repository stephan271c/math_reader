"""Auditable mathematical-command evidence for reconciliation policies."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

from doc_processing.matching.content import PreparedStatementContent


CommandEvidenceCategory = Literal[
    "exact_semantic_agreement",
    "one_sided_command_loss",
    "audited_representational_alias",
    "rendered_projection_resolved",
    "unresolved_unknown_command_difference",
    "structural_lossy_command_conflict",
    "explicit_semantic_operator_conflict",
    "unavailable_or_unrenderable",
]

_CONFLICT_CATEGORIES = frozenset(
    {
        "unresolved_unknown_command_difference",
        "structural_lossy_command_conflict",
        "explicit_semantic_operator_conflict",
    }
)
_RESOLVED_CATEGORIES = frozenset(
    {
        "exact_semantic_agreement",
        "one_sided_command_loss",
        "audited_representational_alias",
        "rendered_projection_resolved",
    }
)
_CATEGORY_REASONS: dict[str, str] = {
    "exact_semantic_agreement": "command_signatures_agree_exactly",
    "one_sided_command_loss": "command_evidence_is_present_on_only_one_side",
    "audited_representational_alias": "audited_baseline_dots_alias",
    "rendered_projection_resolved": (
        "strict_rendered_projection_resolved_source_command_difference"
    ),
    "unresolved_unknown_command_difference": "unknown_command_signatures_disagree",
    "structural_lossy_command_conflict": (
        "lossy_structural_command_families_or_counts_disagree"
    ),
    "explicit_semantic_operator_conflict": (
        "identity_bearing_mathematical_operators_disagree"
    ),
    "unavailable_or_unrenderable": ("command_evidence_is_unavailable_or_unrenderable"),
}

# This deliberately remains smaller than TeX's dots family.  ``\dots`` and
# ``\ldots`` both produce baseline ellipses in the statement/OCR surfaces used
# here.  Centered, vertical, and diagonal variants are not interchangeable.
_AUDITED_UNKNOWN_ALIASES = {
    "dots": "baseline_dots",
    "ldots": "baseline_dots",
}

# Commands in the shared semantic token map survive normalization as tokens.
# These commands do not, so retain the distinctions explicitly here.  This is
# a safety vocabulary, not a general TeX ontology.
_UNKNOWN_SEMANTIC_OPERATORS: dict[str, tuple[str, str]] = {
    "boxplus": ("boxed_operator", "boxplus"),
    "boxtimes": ("boxed_operator", "boxtimes"),
    "Box": ("modal_shape", "Box"),
    "square": ("modal_shape", "square"),
    "nrightarrow": ("arrow", "not_to"),
    "nleftarrow": ("arrow", "not_from"),
    "nleftrightarrow": ("arrow", "not_iff"),
    "nRightarrow": ("arrow", "not_implies"),
    "nLeftarrow": ("arrow", "not_implied_by"),
    "nLeftrightarrow": ("arrow", "not_equivalent"),
}

# A conflict is inferred from normalized tokens only when removing the operator
# tokens makes the remaining sequences exactly equal.  That narrow shape avoids
# calling an omitted clause an operator substitution merely because the longer
# statement contains an additional relation.
_SEMANTIC_TOKEN_AXES: dict[str, tuple[str, str]] = {
    "to": ("arrow", "to"),
    "from": ("arrow", "from"),
    "iff": ("arrow", "iff"),
    "implies": ("arrow", "implies"),
    "mapsto": ("arrow", "mapsto"),
    "in": ("membership_relation", "in"),
    "notin": ("membership_relation", "notin"),
    "contains": ("membership_relation", "contains"),
    "subset": ("membership_relation", "subset"),
    "subseteq": ("membership_relation", "subseteq"),
    "supset": ("membership_relation", "supset"),
    "supseteq": ("membership_relation", "supseteq"),
    "le": ("ordered_relation", "le"),
    "ge": ("ordered_relation", "ge"),
    "lt": ("ordered_relation", "lt"),
    "gt": ("ordered_relation", "gt"),
    "ne": ("ordered_relation", "ne"),
    "approx": ("ordered_relation", "approx"),
}


@dataclass(frozen=True, slots=True)
class CommandEvidenceSignature:
    """The command evidence erased from one normalized statement body."""

    lossy_commands: tuple[str, ...]
    unknown_commands: tuple[str, ...]

    @classmethod
    def from_prepared(
        cls, content: PreparedStatementContent
    ) -> CommandEvidenceSignature:
        return cls(content.lossy_commands, content.unknown_commands)

    @property
    def empty(self) -> bool:
        return not self.lossy_commands and not self.unknown_commands

    def to_payload(self) -> dict[str, list[str]]:
        return {
            "lossy_commands": list(self.lossy_commands),
            "unknown_commands": list(self.unknown_commands),
        }


@dataclass(frozen=True, slots=True)
class CommandEvidence:
    """One categorical command comparison with its original signatures."""

    category: CommandEvidenceCategory
    source_signature: CommandEvidenceSignature | None
    candidate_signature: CommandEvidenceSignature | None
    reason: str
    raw_source_signature: CommandEvidenceSignature | None = None

    def __post_init__(self) -> None:
        validate_command_evidence_fields(
            category=self.category,
            reason=self.reason,
            resolved=self.resolved,
            conflicting=self.conflicting,
        )

    @property
    def conflicting(self) -> bool:
        """Whether the category records an explicit mathematical conflict."""

        return self.category in _CONFLICT_CATEGORIES

    @property
    def resolved(self) -> bool:
        """Whether command evidence is usable without an unresolved conflict."""

        return self.category in _RESOLVED_CATEGORIES

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "category": self.category,
            "conflicting": self.conflicting,
            "resolved": self.resolved,
            "reason": self.reason,
            "source_signature": (
                self.source_signature.to_payload()
                if self.source_signature is not None
                else None
            ),
            "candidate_signature": (
                self.candidate_signature.to_payload()
                if self.candidate_signature is not None
                else None
            ),
        }
        if self.raw_source_signature is not None:
            payload["raw_source_signature"] = self.raw_source_signature.to_payload()
        return payload


def _canonical_unknown_commands(commands: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sorted(_AUDITED_UNKNOWN_ALIASES.get(item, item) for item in commands))


def _semantic_axes(content: PreparedStatementContent) -> dict[str, Counter[str]]:
    axes: dict[str, Counter[str]] = {}
    for command in content.unknown_commands:
        semantic = _UNKNOWN_SEMANTIC_OPERATORS.get(command)
        if semantic is not None:
            axis, value = semantic
            axes.setdefault(axis, Counter())[value] += 1
    for token in content.tokens:
        semantic = _SEMANTIC_TOKEN_AXES.get(token)
        if semantic is not None:
            axis, value = semantic
            axes.setdefault(axis, Counter())[value] += 1
    return axes


def _semantic_token_sequence(
    content: PreparedStatementContent,
) -> tuple[tuple[str, str], ...]:
    """Keep the local order of normalized semantic operators.

    Command signatures deliberately remain unordered because normalization does
    not retain their raw offsets. Normalized operator tokens do retain order,
    which is enough to catch substitutions hidden by equal global counters.
    """

    return tuple(
        semantic
        for token in content.tokens
        if (semantic := _SEMANTIC_TOKEN_AXES.get(token)) is not None
    )


def _without_semantic_tokens(content: PreparedStatementContent) -> tuple[str, ...]:
    return tuple(token for token in content.tokens if token not in _SEMANTIC_TOKEN_AXES)


def _ordered_subsequence(shorter: tuple[str, ...], longer: tuple[str, ...]) -> bool:
    cursor = iter(longer)
    return all(any(candidate == token for candidate in cursor) for token in shorter)


def _nonsemantic_content_is_order_aligned(
    source: PreparedStatementContent,
    candidate: PreparedStatementContent,
) -> bool:
    source_tokens = _without_semantic_tokens(source)
    candidate_tokens = _without_semantic_tokens(candidate)
    shorter, longer = (
        (source_tokens, candidate_tokens)
        if len(source_tokens) <= len(candidate_tokens)
        else (candidate_tokens, source_tokens)
    )
    return _ordered_subsequence(shorter, longer)


def _counter_contains(left: Counter[str], right: Counter[str]) -> bool:
    return not (right - left)


def _has_explicit_semantic_operator_conflict(
    source: PreparedStatementContent,
    candidate: PreparedStatementContent,
) -> bool:
    source_sequence = _semantic_token_sequence(source)
    candidate_sequence = _semantic_token_sequence(candidate)
    if (
        source_sequence != candidate_sequence
        and len(source_sequence) == len(candidate_sequence)
        and _nonsemantic_content_is_order_aligned(source, candidate)
    ):
        # Equal global counters can still attach different operators to the
        # corresponding local occurrences (for example ``x in A`` followed by
        # ``y subset B`` with those operators swapped in the candidate).
        return True

    source_axes = _semantic_axes(source)
    candidate_axes = _semantic_axes(candidate)
    shared_axes = source_axes.keys() & candidate_axes.keys()
    for axis in shared_axes:
        source_values = source_axes[axis]
        candidate_values = candidate_axes[axis]
        if source_values == candidate_values:
            continue
        if _counter_contains(source_values, candidate_values) or _counter_contains(
            candidate_values, source_values
        ):
            # A strict multiset extension can be an operator that exists only in
            # omitted content. It is not evidence of a corresponding substitution.
            continue
        if _nonsemantic_content_is_order_aligned(source, candidate):
            return True

    # Erasing one of the explicitly enumerated identity-bearing operators is
    # not ordinary one-sided OCR command loss.  Keep it fail-closed for repair
    # policies even though the legacy authoritative boolean remains unchanged.
    exclusive_axes = source_axes.keys() ^ candidate_axes.keys()
    if exclusive_axes and (
        any(
            command in _UNKNOWN_SEMANTIC_OPERATORS
            for command in (*source.unknown_commands, *candidate.unknown_commands)
        )
    ):
        return _nonsemantic_content_is_order_aligned(source, candidate)
    return False


def validate_command_evidence_fields(
    *,
    category: str,
    reason: str,
    resolved: bool,
    conflicting: bool,
) -> None:
    """Reject contradictory serialized command-evidence fields."""

    expected_reason = _CATEGORY_REASONS.get(category)
    if expected_reason is None:
        raise ValueError(f"unknown command evidence category: {category!r}")
    if reason != expected_reason:
        raise ValueError("command evidence reason does not agree with its category")
    if resolved != (category in _RESOLVED_CATEGORIES):
        raise ValueError("command evidence resolution bit contradicts its category")
    if conflicting != (category in _CONFLICT_CATEGORIES):
        raise ValueError("command evidence conflict bit contradicts its category")


def _classify_effective_command_evidence(
    source: PreparedStatementContent,
    candidate: PreparedStatementContent,
) -> CommandEvidence:
    source_signature = CommandEvidenceSignature.from_prepared(source)
    candidate_signature = CommandEvidenceSignature.from_prepared(candidate)

    if _has_explicit_semantic_operator_conflict(source, candidate):
        return CommandEvidence(
            category="explicit_semantic_operator_conflict",
            source_signature=source_signature,
            candidate_signature=candidate_signature,
            reason="identity_bearing_mathematical_operators_disagree",
        )

    if source_signature == candidate_signature:
        return CommandEvidence(
            category="exact_semantic_agreement",
            source_signature=source_signature,
            candidate_signature=candidate_signature,
            reason="command_signatures_agree_exactly",
        )

    if source_signature.empty != candidate_signature.empty:
        return CommandEvidence(
            category="one_sided_command_loss",
            source_signature=source_signature,
            candidate_signature=candidate_signature,
            reason="command_evidence_is_present_on_only_one_side",
        )

    if source.lossy_commands != candidate.lossy_commands:
        return CommandEvidence(
            category="structural_lossy_command_conflict",
            source_signature=source_signature,
            candidate_signature=candidate_signature,
            reason="lossy_structural_command_families_or_counts_disagree",
        )

    if (
        source.unknown_commands != candidate.unknown_commands
        and _canonical_unknown_commands(source.unknown_commands)
        == _canonical_unknown_commands(candidate.unknown_commands)
    ):
        return CommandEvidence(
            category="audited_representational_alias",
            source_signature=source_signature,
            candidate_signature=candidate_signature,
            reason="audited_baseline_dots_alias",
        )

    return CommandEvidence(
        category="unresolved_unknown_command_difference",
        source_signature=source_signature,
        candidate_signature=candidate_signature,
        reason="unknown_command_signatures_disagree",
    )


def classify_command_evidence(
    source: PreparedStatementContent | None,
    candidate: PreparedStatementContent | None,
    *,
    raw_source: PreparedStatementContent | None = None,
) -> CommandEvidence:
    """Classify command evidence for a repair candidate.

    ``source`` is the effective representation used by the caller.  When it is
    a successful strict rendered-TeX projection, ``raw_source`` may retain the
    pre-projection evidence.  Missing effective content represents unavailable
    or abstained rendering and fails closed without inventing equality.
    """

    raw_signature = (
        CommandEvidenceSignature.from_prepared(raw_source)
        if raw_source is not None
        else None
    )
    if source is None or candidate is None:
        return CommandEvidence(
            category="unavailable_or_unrenderable",
            source_signature=(
                CommandEvidenceSignature.from_prepared(source)
                if source is not None
                else None
            ),
            candidate_signature=(
                CommandEvidenceSignature.from_prepared(candidate)
                if candidate is not None
                else None
            ),
            reason="command_evidence_is_unavailable_or_unrenderable",
            raw_source_signature=raw_signature,
        )

    effective = _classify_effective_command_evidence(source, candidate)
    if raw_source is None:
        return effective

    raw = _classify_effective_command_evidence(raw_source, candidate)
    raw_differs = (
        raw.source_signature != raw.candidate_signature
        or raw.category == "explicit_semantic_operator_conflict"
    )
    if raw_differs and effective.category in {
        "exact_semantic_agreement",
        "audited_representational_alias",
    }:
        return CommandEvidence(
            category="rendered_projection_resolved",
            source_signature=effective.source_signature,
            candidate_signature=effective.candidate_signature,
            reason="strict_rendered_projection_resolved_source_command_difference",
            raw_source_signature=raw_signature,
        )
    return CommandEvidence(
        category=effective.category,
        source_signature=effective.source_signature,
        candidate_signature=effective.candidate_signature,
        reason=effective.reason,
        raw_source_signature=raw_signature,
    )


def has_conflicting_command_evidence(
    left: PreparedStatementContent,
    right: PreparedStatementContent,
) -> bool:
    """Reject explicit conflicts without penalizing one-sided OCR command loss.

    This is the authoritative identity compatibility contract.  Keep it
    independent from the richer repair-candidate categorizer so diagnostics and
    audited aliases cannot silently relax existing identity behavior.
    """

    return any(
        left_commands and right_commands and left_commands != right_commands
        for left_commands, right_commands in (
            (left.lossy_commands, right.lossy_commands),
            (left.unknown_commands, right.unknown_commands),
        )
    )


__all__ = [
    "CommandEvidence",
    "CommandEvidenceCategory",
    "CommandEvidenceSignature",
    "classify_command_evidence",
    "has_conflicting_command_evidence",
    "validate_command_evidence_fields",
]
