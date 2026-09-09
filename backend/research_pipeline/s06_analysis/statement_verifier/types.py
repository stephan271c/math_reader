"""Verifier DTOs and serialized report invariants."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

from doc_processing.latex_utils.statements.types import (
    TYPE_ALIASES as STATEMENT_TYPE_ALIASES,
)
from doc_processing.matching.types import MatchScores
from doc_processing.references.signatures import ReferenceSignature

from ..confusion_metrics import ConfusionMetrics

STRICTNESS_PRESETS: dict[str, dict[str, float]] = {
    "balanced": {
        "min_composite": 78.0,
        "min_token_set": 72.0,
        "min_partial": 86.0,
        "min_len_ratio": 0.60,
        "cov_min_composite": 84.0,
        "cov_min_token_set": 88.0,
        "cov_min_recall": 0.82,
    },
    "strict": {
        "min_composite": 84.0,
        "min_token_set": 78.0,
        "min_partial": 90.0,
        "min_len_ratio": 0.70,
        "cov_min_composite": 84.0,
        "cov_min_token_set": 88.0,
        "cov_min_recall": 0.82,
    },
    "lenient": {
        "min_composite": 72.0,
        "min_token_set": 64.0,
        "min_partial": 78.0,
        "min_len_ratio": 0.50,
        "cov_min_composite": 84.0,
        "cov_min_token_set": 88.0,
        "cov_min_recall": 0.82,
    },
}

SelectionMode = Literal["earliest_acceptable", "best_composite"]
ScanMode = Literal["earliest", "best"]
VerifierMode = Literal["modern", "historical"]
MatchResultType = Literal[
    "matched", "covered", "missing", "truncated_like", "type_mismatch"
]
MatchQuality = Literal["exact", "covered", "none"]
ReferenceAnalysisStatus = Literal["ok", "unavailable"]
ReferenceSignatureCategory = Literal[
    "target_statement", "target_equation", "raw_presence"
]
TypeAgreementAxis = Literal["exact", "alias_equivalent", "mismatch", "unavailable"]


def canonicalize_type(raw: Any) -> str:
    value = str(raw or "").strip().lower()
    return STATEMENT_TYPE_ALIASES.get(value, value)


def classify_statement_type_agreement(
    source_raw: Any,
    candidate_raw: Any,
) -> TypeAgreementAxis:
    """Classify raw type agreement through the shared statement vocabulary."""

    source = str(source_raw or "").strip().lower()
    candidate = str(candidate_raw or "").strip().lower()
    if not source or not candidate:
        return "unavailable"
    if source == candidate:
        return "exact"
    if canonicalize_type(source) == canonicalize_type(candidate):
        return "alias_equivalent"
    return "mismatch"


def tokenize_norm(text: str) -> frozenset[str]:
    return frozenset(text.split()) if text else frozenset()


@dataclass(frozen=True, slots=True)
class ThresholdConfig:
    """Strict and coverage-tier thresholds used by match status policy."""

    min_composite: float
    min_token_set: float
    min_partial: float
    min_len_ratio: float
    cov_min_composite: float
    cov_min_token_set: float
    cov_min_recall: float

    @classmethod
    def from_preset(
        cls,
        strictness: str = "balanced",
        **overrides: float | None,
    ) -> "ThresholdConfig":
        if strictness not in STRICTNESS_PRESETS:
            raise ValueError(f"Unknown strictness preset: {strictness}")

        valid_keys = {field.name for field in fields(cls)}
        invalid_override_keys = set(overrides) - valid_keys
        if invalid_override_keys:
            names = ", ".join(sorted(invalid_override_keys))
            raise ValueError(f"Unknown threshold override key(s): {names}")

        base = STRICTNESS_PRESETS[strictness].copy()
        missing_base_keys = valid_keys - set(base)
        extra_base_keys = set(base) - valid_keys
        if missing_base_keys or extra_base_keys:
            raise ValueError(
                "Threshold preset keys do not match ThresholdConfig fields: "
                f"missing={sorted(missing_base_keys)} extra={sorted(extra_base_keys)}"
            )

        for key, val in overrides.items():
            if val is not None:
                base[key] = val

        return cls(**base)


@dataclass(frozen=True, slots=True)
class VerifierConfig:
    thresholds: ThresholdConfig
    lookahead: int
    selection_mode: SelectionMode
    reorder_recovery: bool
    accept_covered: bool
    collect_diagnostics: bool = False
    reference_analysis: bool = False
    resolved_report_name: str = "resolved_statements.json"


@dataclass(frozen=True, slots=True)
class GoldStatement:
    """Verifier-local one-based row number for a statement from ``statements.json``."""

    index: int
    statement_type: str
    content_raw: str
    content_norm: str
    tokens: frozenset[str]
    normalized_char_count: int
    label: str | None
    line_number: int | None
    raw_statement_type: str = ""
    references: tuple[dict[str, Any], ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class GoldPaper:
    statements: tuple[GoldStatement, ...]
    ref_objects: tuple[dict[str, Any], ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class Candidate:
    """One normalized LLM output statement with report-local ordering identity."""

    global_index: int
    statement_type: str
    statement_raw: str
    statement_norm: str
    tokens: frozenset[str]
    normalized_char_count: int
    part_file: str
    part_number: int
    index_in_part: int
    raw_statement_type: str = ""


@dataclass(frozen=True, slots=True)
class CandidatePosition:
    part_file: str
    index_in_part: int


@dataclass(frozen=True, slots=True)
class ResolvedReferenceIndex:
    """Resolved-reference lookup maps keyed by verifier candidate identity."""

    report_path: Path | str
    candidate_global_to_statement: dict[int, dict[str, Any]]
    global_index_by_resolved: dict[int, int]
    part_position_to_statement: dict[CandidatePosition, dict[str, Any]]


@dataclass(frozen=True, slots=True)
class ScoredCandidate:
    index: int
    candidate: Candidate
    scores: MatchScores


@dataclass(frozen=True, slots=True)
class CoverageMetrics:
    """Coverage evidence persisted even when the report result is not covered."""

    token_recall: float
    token_precision: float
    accepted_by: str

    def to_dict(self) -> dict[str, float | str]:
        return {
            "token_recall": round(self.token_recall, 4),
            "token_precision": round(self.token_precision, 4),
            "accepted_by": self.accepted_by,
        }


@dataclass(frozen=True, slots=True)
class CandidateReport:
    part_file: str
    part_number: int
    index_in_part: int
    global_index: int
    type: str
    excerpt: str
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "part_file": self.part_file,
            "part_number": self.part_number,
            "index_in_part": self.index_in_part,
            "global_index": self.global_index,
            "type": self.type,
            "excerpt": self.excerpt,
            "metrics": self.metrics,
        }


@dataclass(frozen=True, slots=True)
class ReferenceSignatureCount:
    signature: ReferenceSignature
    count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "signature": self.signature.to_dict(),
            "count": self.count,
        }


@dataclass(slots=True)
class ReferenceStatementDiff:
    status: ReferenceAnalysisStatus
    reason: str | None
    gold_total: int = 0
    found_total: int = 0
    missing_total: int = 0
    extra_total: int = 0
    gold_link_total: int = 0
    correct_link_total: int = 0
    missing_link_total: int = 0
    extra_pred_link_total: int = 0
    gold_mention_unavailable_total: int = 0
    gold_link_unavailable_total: int = 0
    by_kind: dict[str, dict[str, int]] = field(default_factory=dict)
    missing_signatures: list[ReferenceSignatureCount] | None = None
    extra_signatures: list[ReferenceSignatureCount] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "gold_total": self.gold_total,
            "found_total": self.found_total,
            "missing_total": self.missing_total,
            "extra_total": self.extra_total,
            "gold_link_total": self.gold_link_total,
            "correct_link_total": self.correct_link_total,
            "missing_link_total": self.missing_link_total,
            "extra_pred_link_total": self.extra_pred_link_total,
            "gold_mention_unavailable_total": self.gold_mention_unavailable_total,
            "gold_link_unavailable_total": self.gold_link_unavailable_total,
            "by_kind": self.by_kind,
            "missing_signatures": [item.to_dict() for item in self.missing_signatures]
            if self.missing_signatures is not None
            else None,
            "extra_signatures": [item.to_dict() for item in self.extra_signatures]
            if self.extra_signatures is not None
            else None,
        }


@dataclass(slots=True)
class ReferenceSummary:
    statements_total: int = 0
    statements_with_gold_refs: int = 0
    gold_total: int = 0
    found_total: int = 0
    missing_total: int = 0
    extra_total: int = 0
    gold_link_total: int = 0
    correct_link_total: int = 0
    missing_link_total: int = 0
    extra_pred_link_total: int = 0
    gold_mention_unavailable_total: int = 0
    gold_link_unavailable_total: int = 0

    def to_dict(self) -> dict[str, int | float | None]:
        mention_metrics = ConfusionMetrics.from_counts(
            true_positive=self.found_total,
            false_positive=self.extra_total,
            false_negative=self.missing_total,
        )
        link_metrics = ConfusionMetrics.from_counts(
            true_positive=self.correct_link_total,
            false_positive=self.extra_pred_link_total,
            false_negative=self.missing_link_total,
        )
        return {
            "statements_total": self.statements_total,
            "statements_with_gold_refs": self.statements_with_gold_refs,
            "gold_total": self.gold_total,
            "found_total": self.found_total,
            "missing_total": self.missing_total,
            "extra_total": self.extra_total,
            "gold_link_total": self.gold_link_total,
            "correct_link_total": self.correct_link_total,
            "missing_link_total": self.missing_link_total,
            "extra_pred_link_total": self.extra_pred_link_total,
            "gold_mention_unavailable_total": self.gold_mention_unavailable_total,
            "gold_link_unavailable_total": self.gold_link_unavailable_total,
            "recall": mention_metrics.recall,
            "link_recall": link_metrics.recall,
        }


@dataclass(slots=True)
class ReferenceAnalysisReport:
    enabled: bool
    status: ReferenceAnalysisStatus
    reason: str | None
    summary: ReferenceSummary | None
    by_kind: dict[str, dict[str, int]] = field(default_factory=dict)
    by_result_bucket: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "status": self.status,
            "reason": self.reason,
            "summary": self.summary.to_dict() if self.summary else None,
            "by_kind": self.by_kind,
            "by_result_bucket": self.by_result_bucket,
        }


@dataclass(frozen=True, slots=True)
class MatchResult:
    """Per-gold statement report row with enforced result/quality consistency."""

    gold_index: int
    gold_type: str
    gold_label: str | None
    gold_line_number: int | None
    gold_excerpt: str
    result: MatchResultType
    reason: str
    match_quality: MatchQuality
    coverage_metrics: CoverageMetrics | None
    recovered_out_of_window: bool
    reference_candidate: CandidateReport | None
    best_same_type_candidate: CandidateReport | None
    best_cross_type_candidate: CandidateReport | None
    reference_comparison: ReferenceStatementDiff | None = None

    def __post_init__(self) -> None:
        if self.result in ("matched", "covered") and self.reference_candidate is None:
            raise ValueError(
                f"{self.result!r} MatchResult requires reference_candidate"
            )
        if self.result == "matched" and self.match_quality != "exact":
            raise ValueError("'matched' MatchResult requires match_quality='exact'")
        if self.result == "covered":
            if self.match_quality != "covered":
                raise ValueError(
                    "'covered' MatchResult requires match_quality='covered'"
                )
            if self.coverage_metrics is None:
                raise ValueError("'covered' MatchResult requires coverage_metrics")
        if (
            self.result in ("missing", "truncated_like", "type_mismatch")
            and self.match_quality != "none"
        ):
            raise ValueError(
                f"{self.result!r} MatchResult requires match_quality='none'"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "gold_index": self.gold_index,
            "gold_type": self.gold_type,
            "gold_label": self.gold_label,
            "gold_line_number": self.gold_line_number,
            "gold_excerpt": self.gold_excerpt,
            "result": self.result,
            "reason": self.reason,
            "match_quality": self.match_quality,
            "coverage_metrics": self.coverage_metrics.to_dict()
            if self.coverage_metrics
            else None,
            "recovered_out_of_window": self.recovered_out_of_window,
            "reference_candidate": self.reference_candidate.to_dict()
            if self.reference_candidate
            else None,
            "best_same_type_candidate": self.best_same_type_candidate.to_dict()
            if self.best_same_type_candidate
            else None,
            "best_cross_type_candidate": self.best_cross_type_candidate.to_dict()
            if self.best_cross_type_candidate
            else None,
            "reference_comparison": self.reference_comparison.to_dict()
            if self.reference_comparison
            else None,
        }


@dataclass(frozen=True, slots=True)
class ParseIssue:
    file: str
    error: str

    def to_dict(self) -> dict[str, str]:
        return {"file": self.file, "error": self.error}


@dataclass(frozen=True, slots=True)
class ParseWarning:
    file: str
    warning: str
    index_in_response: int | None = None

    def to_dict(self) -> dict[str, str | int]:
        payload: dict[str, str | int] = {"file": self.file, "warning": self.warning}
        if self.index_in_response is not None:
            payload["index_in_response"] = self.index_in_response
        return payload


@dataclass(slots=True)
class VerificationSummary:
    """Aggregated count payload written under ``summary`` in the report JSON."""

    gold_total: int = 0
    matched_exact: int = 0
    matched_covered: int = 0
    matched_total: int = 0
    matched_full: int = 0
    missing: int = 0
    truncated_like: int = 0
    type_mismatch_only: int = 0
    unmatched_total: int = 0
    output_total: int = 0
    output_files: int = 0
    parse_errors: int = 0
    skipped_candidates: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "gold_total": self.gold_total,
            "matched_exact": self.matched_exact,
            "matched_covered": self.matched_covered,
            "matched_total": self.matched_total,
            "matched_full": self.matched_full,
            "missing": self.missing,
            "truncated_like": self.truncated_like,
            "type_mismatch_only": self.type_mismatch_only,
            "unmatched_total": self.unmatched_total,
            "output_total": self.output_total,
            "output_files": self.output_files,
            "parse_errors": self.parse_errors,
            "skipped_candidates": self.skipped_candidates,
        }


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Top-level JSON report persisted by ``verify_paper``."""

    paper_id: str
    status: str
    status_strict: str
    status_coverage: str
    summary: VerificationSummary
    config: dict[str, Any]
    parse_errors: list[dict[str, Any]]
    parse_warnings: list[dict[str, Any]]
    matches: list[MatchResult]
    report_path: str
    reference_analysis: ReferenceAnalysisReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "status": self.status,
            "status_strict": self.status_strict,
            "status_coverage": self.status_coverage,
            "summary": self.summary.to_dict(),
            "config": self.config,
            "parse_errors": self.parse_errors,
            "parse_warnings": self.parse_warnings,
            "matches": [match.to_dict() for match in self.matches],
            "report_path": self.report_path,
            "reference_analysis": self.reference_analysis.to_dict()
            if self.reference_analysis
            else None,
        }


class VerifierInputError(RuntimeError):
    """Raised when missing or invalid verifier inputs prevent a comparable run."""

    def __init__(self, errors: list[dict[str, str]]) -> None:
        self.errors = errors
        super().__init__(f"Found {len(errors)} verifier input issue(s)")
