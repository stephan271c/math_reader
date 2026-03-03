from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Literal

TYPE_ALIASES: dict[str, str] = {
    "thm": "theorem",
    "lem": "lemma",
    "prop": "proposition",
    "cor": "corollary",
    "def": "definition",
    "defn": "definition",
    "ex": "example",
    "rem": "remark",
}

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
MatchResultType = Literal["matched", "covered", "missing", "truncated_like", "type_mismatch"]
MatchQuality = Literal["exact", "covered", "none"]


def canonicalize_type(raw: Any) -> str:
    value = str(raw or "").strip().lower()
    return TYPE_ALIASES.get(value, value)


def tokenize_norm(text: str) -> frozenset[str]:
    return frozenset(text.split()) if text else frozenset()


@dataclass(frozen=True, slots=True)
class ThresholdConfig:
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
    include_diagnostics: bool = True


@dataclass(frozen=True, slots=True)
class MatchScores:
    token_set_ratio: float
    token_ratio: float
    partial_ratio: float
    composite: float
    len_ratio: float
    token_recall: float
    token_precision: float

    def as_dict(self, precision: int = 4) -> dict[str, float]:
        return {field.name: round(getattr(self, field.name), precision) for field in fields(self)}

    @staticmethod
    def perfect() -> "MatchScores":
        return MatchScores(100.0, 100.0, 100.0, 100.0, 1.0, 1.0, 1.0)


@dataclass(frozen=True, slots=True)
class GoldStatement:
    index: int
    statement_type: str
    content_raw: str
    content_norm: str
    tokens: frozenset[str]
    norm_len: int
    label: str | None
    line_number: int | None




@dataclass(frozen=True, slots=True)
class Candidate:
    global_index: int
    statement_type: str
    statement_raw: str
    statement_norm: str
    tokens: frozenset[str]
    norm_len: int
    part_file: str
    part_number: int
    index_in_part: int


@dataclass(frozen=True, slots=True)
class ScoredCandidate:
    index: int
    candidate: Candidate
    scores: MatchScores


@dataclass(frozen=True, slots=True)
class CoverageMetrics:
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


@dataclass(slots=True)
class MatchResult:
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
    best_same_type_candidate: CandidateReport | None
    best_cross_type_candidate: CandidateReport | None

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
            "coverage_metrics": self.coverage_metrics.to_dict() if self.coverage_metrics else None,
            "recovered_out_of_window": self.recovered_out_of_window,
            "best_same_type_candidate": self.best_same_type_candidate.to_dict()
            if self.best_same_type_candidate
            else None,
            "best_cross_type_candidate": self.best_cross_type_candidate.to_dict()
            if self.best_cross_type_candidate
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
        }


class ParseabilityError(RuntimeError):
    def __init__(self, errors: list[dict[str, str]]) -> None:
        self.errors = errors
        super().__init__(f"Found {len(errors)} unparseable llm_output file(s)")
