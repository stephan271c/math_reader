"""Ordered, asymmetric evidence for PDF-to-Markdown text comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

from rapidfuzz.distance import Levenshtein

from doc_processing.matching.normalization import RenderedAlignmentTokens


AlignmentEvidenceClass = Literal[
    "exact",
    "compact_exact",
    "ordered_approximate",
    "bounded_edge_or_gap",
    "interpolated",
]
AlignmentMode = Literal[
    "full",
    "compact",
    "prefix",
    "suffix",
    "gapped",
    "interpolated",
]
_ALIGNMENT_MODES: tuple[AlignmentMode, ...] = (
    "full",
    "compact",
    "prefix",
    "suffix",
    "gapped",
    "interpolated",
)

AlignmentPairKind = Literal["exact", "small_typo"]


@dataclass(frozen=True, slots=True)
class OrderedTokenPair:
    source_index: int
    candidate_index: int
    kind: AlignmentPairKind


@dataclass(frozen=True, slots=True)
class OrderedAlignmentEvidence:
    """Irreducible decision evidence for one bounded layout candidate.

    Consequences of the reconciled counts are properties so producers cannot
    supply mutually contradictory coverage, precision, edit, or class fields.
    Pair-level alignment traces were review-only and are intentionally not
    retained on production candidates.
    """

    source_token_count: int
    matched_ordered_source_tokens: int
    candidate_token_count: int
    substitutions: int
    mode: AlignmentMode
    compact_equivalent: bool
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.mode not in _ALIGNMENT_MODES:
            raise ValueError(f"Unknown ordered alignment mode: {self.mode!r}")
        if not isinstance(self.compact_equivalent, bool):
            raise ValueError(
                "OrderedAlignmentEvidence.compact_equivalent must be a boolean"
            )
        if not isinstance(self.warnings, tuple) or any(
            not isinstance(warning, str) for warning in self.warnings
        ):
            raise ValueError(
                "OrderedAlignmentEvidence.warnings must be a tuple of strings"
            )
        for field_name in (
            "source_token_count",
            "matched_ordered_source_tokens",
            "candidate_token_count",
            "substitutions",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(
                    f"OrderedAlignmentEvidence.{field_name} must be a non-negative integer"
                )

        supported = self.supported_source_tokens
        if supported > self.source_token_count:
            raise ValueError(
                "OrderedAlignmentEvidence supported source tokens exceed source token count"
            )
        if supported > self.candidate_token_count:
            raise ValueError(
                "OrderedAlignmentEvidence supported source tokens exceed candidate token count"
            )
        if self.compact_equivalent and (
            not self.source_token_count or not self.candidate_token_count
        ):
            raise ValueError(
                "OrderedAlignmentEvidence compact equivalence requires non-empty spans"
            )
        if self.compact_equivalent and self.exact:
            raise ValueError(
                "OrderedAlignmentEvidence exact spans cannot also be compact-equivalent"
            )

    @property
    def source_coverage(self) -> float:
        return (
            self.supported_source_tokens / self.source_token_count
            if self.source_token_count
            else 1.0
        )

    @property
    def missing_source_tokens(self) -> int:
        return self.source_token_count - self.supported_source_tokens

    @property
    def unexplained_candidate_tokens(self) -> int:
        return self.candidate_token_count - self.supported_source_tokens

    @property
    def candidate_precision(self) -> float:
        return (
            self.supported_source_tokens / self.candidate_token_count
            if self.candidate_token_count
            else 1.0
        )

    @property
    def span_length_difference(self) -> int:
        return self.candidate_token_count - self.source_token_count

    @property
    def exact(self) -> bool:
        return (
            self.source_token_count == self.candidate_token_count
            and self.matched_ordered_source_tokens == self.source_token_count
            and self.substitutions == 0
        )

    @property
    def compact_exact(self) -> bool:
        return self.compact_equivalent

    @property
    def evidence_class(self) -> AlignmentEvidenceClass:
        return _evidence_class(
            mode=self.mode,
            exact=self.exact,
            compact_exact=self.compact_exact,
        )

    @property
    def edit_cost(self) -> int:
        return (
            self.substitutions
            + 2 * self.missing_source_tokens
            + self.unexplained_candidate_tokens
        )

    @property
    def supported_source_tokens(self) -> int:
        return self.matched_ordered_source_tokens + self.substitutions

    @property
    def is_reliable_anchor(self) -> bool:
        if self.evidence_class in {"exact", "compact_exact"}:
            return True
        return (
            self.supported_source_tokens >= 3
            and self.source_coverage >= 0.75
            and self.substitutions <= 1
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "candidate_precision": self.candidate_precision,
            "candidate_token_count": self.candidate_token_count,
            "compact_exact": self.compact_exact,
            "edit_cost": self.edit_cost,
            "evidence_class": self.evidence_class,
            "exact": self.exact,
            "matched_ordered_source_tokens": self.matched_ordered_source_tokens,
            "missing_source_tokens": self.missing_source_tokens,
            "mode": self.mode,
            "source_coverage": self.source_coverage,
            "source_token_count": self.source_token_count,
            "span_length_difference": self.span_length_difference,
            "substitutions": self.substitutions,
            "unexplained_candidate_tokens": self.unexplained_candidate_tokens,
            "warnings": list(self.warnings),
        }


def _substitution_cost(source: str, candidate: str) -> int:
    # RapidFuzz is already a production dependency. Its bounded unit-cost
    # character distance preserves the historical single-edit typo threshold.
    return 1 if Levenshtein.distance(source, candidate, score_cutoff=1) <= 1 else 3


@dataclass(frozen=True, slots=True)
class _AlignmentStep:
    source_index: int | None
    candidate_index: int | None
    kind: Literal["exact", "small_typo", "substitution", "deletion", "insertion"]
    cost: int


def _align_tokens(
    source: tuple[str, ...],
    candidate: tuple[str, ...],
) -> tuple[_AlignmentStep, ...]:
    """Return one deterministic minimum-cost global token alignment.

    Insertions cost 1, source deletions 2, exact diagonals 0, single-character
    typos 1, and other substitutions 3. All ties prefer the diagonal (including
    a cost-3 substitution), then deletion, then insertion. Keeping the selected
    operation at each cell preserves that traceback with only two cost rows.
    """
    if source == candidate:
        # Only exact diagonals can form a zero-cost path, even with repeated
        # tokens. Emit their original coordinates without a quadratic table.
        return tuple(
            _AlignmentStep(index, index, "exact", 0) for index in range(len(source))
        )

    columns = len(candidate) + 1
    previous = list(range(columns))
    operations: list[bytearray] = []
    for source_index, source_value in enumerate(source, start=1):
        current = [source_index * 2] + [0] * len(candidate)
        row = bytearray(columns)
        for candidate_index, candidate_value in enumerate(candidate, start=1):
            diagonal_cost = (
                0
                if source_value == candidate_value
                else _substitution_cost(source_value, candidate_value)
            )
            diagonal = previous[candidate_index - 1] + diagonal_cost
            deletion = previous[candidate_index] + 2
            insertion = current[candidate_index - 1] + 1
            if diagonal <= deletion and diagonal <= insertion:
                current[candidate_index] = diagonal
                # Codes 0/1/3 retain both the diagonal's kind and its cost.
                row[candidate_index] = diagonal_cost
            elif deletion <= insertion:
                current[candidate_index] = deletion
                row[candidate_index] = 4
            else:
                current[candidate_index] = insertion
                row[candidate_index] = 5
        operations.append(row)
        previous = current

    steps: list[_AlignmentStep] = []
    source_index = len(source)
    candidate_index = len(candidate)
    while source_index or candidate_index:
        operation = (
            operations[source_index - 1][candidate_index]
            if source_index and candidate_index
            else 4
            if source_index
            else 5
        )
        if operation <= 3:
            kind = (
                "exact"
                if operation == 0
                else "small_typo"
                if operation == 1
                else "substitution"
            )
            steps.append(
                _AlignmentStep(source_index - 1, candidate_index - 1, kind, operation)
            )
            source_index -= 1
            candidate_index -= 1
        elif operation == 4:
            steps.append(_AlignmentStep(source_index - 1, None, "deletion", 2))
            source_index -= 1
        else:
            steps.append(_AlignmentStep(None, candidate_index - 1, "insertion", 1))
            candidate_index -= 1
    steps.reverse()
    return tuple(steps)


def _evidence_class(
    *,
    mode: AlignmentMode,
    exact: bool,
    compact_exact: bool,
) -> AlignmentEvidenceClass:
    if mode == "interpolated":
        return "interpolated"
    if exact and mode == "full":
        return "exact"
    if compact_exact:
        return "compact_exact"
    if mode in {"prefix", "suffix", "gapped"}:
        return "bounded_edge_or_gap"
    return "ordered_approximate"


def ordered_alignment_evidence(
    source: tuple[str, ...],
    candidate: tuple[str, ...],
    *,
    mode: AlignmentMode = "full",
    warnings: tuple[str, ...] = (),
) -> OrderedAlignmentEvidence:
    steps = _align_tokens(source, candidate)
    matched = sum(step.kind == "exact" for step in steps)
    substitutions = sum(step.kind == "small_typo" for step in steps)
    exact = source == candidate
    compact_exact = (
        not exact
        and bool(source and candidate)
        and "".join(source) == "".join(candidate)
    )

    evidence_warnings = set(warnings)
    if compact_exact:
        evidence_warnings.add("compact_token_boundaries_erased")
        if "minus" in source or "minus" in candidate:
            evidence_warnings.add("compact_hyphen_minus_is_semantic")

    return OrderedAlignmentEvidence(
        source_token_count=len(source),
        matched_ordered_source_tokens=matched,
        candidate_token_count=len(candidate),
        substitutions=substitutions,
        mode=mode,
        compact_equivalent=compact_exact,
        warnings=tuple(sorted(evidence_warnings)),
    )


def ordered_token_pairs(
    source: tuple[str, ...],
    candidate: tuple[str, ...],
) -> tuple[OrderedTokenPair, ...]:
    """Return pair-level trace only for callers whose decision consumes it."""
    return tuple(
        OrderedTokenPair(
            step.source_index,
            step.candidate_index,
            cast(AlignmentPairKind, step.kind),
        )
        for step in _align_tokens(source, candidate)
        if step.kind in {"exact", "small_typo"}
        and step.source_index is not None
        and step.candidate_index is not None
    )


def ordered_alignment_for_text(
    source_text: str,
    candidate_text: str,
    *,
    mode: AlignmentMode = "full",
) -> OrderedAlignmentEvidence:
    source = RenderedAlignmentTokens.from_text(source_text)
    candidate = RenderedAlignmentTokens.from_text(candidate_text)
    return ordered_alignment_evidence(
        source.values,
        candidate.values,
        mode=mode,
        warnings=tuple(sorted(set(source.warnings) | set(candidate.warnings))),
    )


__all__ = [
    "AlignmentEvidenceClass",
    "OrderedAlignmentEvidence",
    "OrderedTokenPair",
    "ordered_alignment_evidence",
    "ordered_alignment_for_text",
    "ordered_token_pairs",
]
