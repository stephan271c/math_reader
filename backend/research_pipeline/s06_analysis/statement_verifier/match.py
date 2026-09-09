"""Match gold statements to extracted candidates under ordered scan policy.

The verifier treats extraction order as meaningful: each accepted same-type
match advances a cursor, while diagnostics may still scan forward for better
same-type or cross-type evidence. Optional recovery can repair out-of-order
strict matches after the ordered pass.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass

from doc_processing.matching.scoring import CompositeWeights, composite_upper_bound

from .match_status import is_covered_match, is_full_match, is_truncated_like
from .recovery import reorder_recovery as _apply_reorder_recovery
from .report import build_coverage_metrics, clip_text, scored_to_candidate_report
from .scoring import (
    score_candidate,
    score_candidate_quick,
)
from .types import (
    Candidate,
    GoldStatement,
    MatchResult,
    ScoredCandidate,
    ScanMode,
    SelectionMode,
    ThresholdConfig,
)


@dataclass(slots=True)
class SameTypeScan:
    best_window: ScoredCandidate | None = None
    best_forward: ScoredCandidate | None = None
    strict_window: ScoredCandidate | None = None
    covered_window: ScoredCandidate | None = None
    strict_far: ScoredCandidate | None = None
    covered_far: ScoredCandidate | None = None


def _best_by_composite(
    current: ScoredCandidate | None, candidate: ScoredCandidate
) -> ScoredCandidate:
    if current is None or candidate.scores.composite > current.scores.composite:
        return candidate
    return current


def _should_skip_expensive_score(
    quick_scores,
    current_best: ScoredCandidate | None,
    cfg: ThresholdConfig,
    *,
    allow_truncation: bool,
    include_diagnostics: bool,
    composite_weights: CompositeWeights | None,
) -> bool:
    """Use quick scores only when they cannot change acceptance or diagnostics."""
    if allow_truncation and quick_scores.len_ratio < cfg.min_len_ratio:
        return False

    upper_bound = composite_upper_bound(
        quick_scores, composite_weights=composite_weights
    )
    min_acceptable = min(cfg.min_composite, cfg.cov_min_composite)
    if upper_bound >= min_acceptable:
        return False

    if not include_diagnostics:
        return True

    if current_best is None:
        return False

    return upper_bound <= current_best.scores.composite


def _scan_same_type_forward(
    gold: GoldStatement,
    candidates: list[Candidate],
    same_indices: list[int],
    cursor: int,
    window_end: int,
    cfg: ThresholdConfig,
    mode: ScanMode,
    include_diagnostics: bool,
    composite_weights: CompositeWeights | None,
) -> SameTypeScan:
    scan = SameTypeScan()
    start = bisect_left(same_indices, cursor)

    for list_pos in range(start, len(same_indices)):
        idx = same_indices[list_pos]
        candidate = candidates[idx]
        quick_scores = (
            score_candidate_quick(gold, candidate)
            if composite_weights is None
            else score_candidate_quick(
                gold, candidate, composite_weights=composite_weights
            )
        )
        if _should_skip_expensive_score(
            quick_scores,
            scan.best_forward,
            cfg,
            allow_truncation=True,
            include_diagnostics=include_diagnostics,
            composite_weights=composite_weights,
        ):
            scores = quick_scores
        else:
            scores = (
                score_candidate(gold, candidate)
                if composite_weights is None
                else score_candidate(
                    gold, candidate, composite_weights=composite_weights
                )
            )
        scored = ScoredCandidate(index=idx, candidate=candidate, scores=scores)

        scan.best_forward = _best_by_composite(scan.best_forward, scored)
        in_window = idx < window_end

        if in_window:
            scan.best_window = _best_by_composite(scan.best_window, scored)

            if is_full_match(scores, cfg):
                if mode == "earliest":
                    if scan.strict_window is None:
                        scan.strict_window = scored
                        if not include_diagnostics:
                            break
                else:
                    scan.strict_window = _best_by_composite(scan.strict_window, scored)

            if is_covered_match(scores, cfg):
                if mode == "earliest":
                    if scan.covered_window is None:
                        scan.covered_window = scored
                else:
                    scan.covered_window = _best_by_composite(
                        scan.covered_window, scored
                    )
            continue

        if is_full_match(scores, cfg):
            scan.strict_far = _best_by_composite(scan.strict_far, scored)
        if is_covered_match(scores, cfg):
            scan.covered_far = _best_by_composite(scan.covered_far, scored)

    return scan


def _scan_cross_type_forward(
    gold: GoldStatement,
    candidates: list[Candidate],
    cursor: int,
    cfg: ThresholdConfig,
    composite_weights: CompositeWeights | None,
) -> tuple[ScoredCandidate | None, ScoredCandidate | None]:
    best_cross_forward: ScoredCandidate | None = None
    cross_strict_forward: ScoredCandidate | None = None

    for idx in range(cursor, len(candidates)):
        candidate = candidates[idx]
        if candidate.statement_type == gold.statement_type:
            continue

        quick_scores = (
            score_candidate_quick(gold, candidate)
            if composite_weights is None
            else score_candidate_quick(
                gold, candidate, composite_weights=composite_weights
            )
        )
        if _should_skip_expensive_score(
            quick_scores,
            best_cross_forward,
            cfg,
            allow_truncation=False,
            include_diagnostics=True,
            composite_weights=composite_weights,
        ):
            scores = quick_scores
        else:
            scores = (
                score_candidate(gold, candidate)
                if composite_weights is None
                else score_candidate(
                    gold, candidate, composite_weights=composite_weights
                )
            )
        scored = ScoredCandidate(index=idx, candidate=candidate, scores=scores)
        best_cross_forward = _best_by_composite(best_cross_forward, scored)

        if is_full_match(scores, cfg):
            cross_strict_forward = _best_by_composite(cross_strict_forward, scored)

    return best_cross_forward, cross_strict_forward


def _match_one_statement(
    gold: GoldStatement,
    candidates: list[Candidate],
    by_type: dict[str, list[int]],
    cursor: int,
    lookahead: int,
    cfg: ThresholdConfig,
    mode: ScanMode,
    accept_covered: bool,
    include_diagnostics: bool,
    composite_weights: CompositeWeights | None,
) -> tuple[MatchResult, int]:
    total = len(candidates)
    window_end = min(total, cursor + max(1, lookahead))

    same_scan = _scan_same_type_forward(
        gold,
        candidates,
        by_type.get(gold.statement_type, []),
        cursor,
        window_end,
        cfg,
        mode,
        include_diagnostics,
        composite_weights,
    )

    if (
        accept_covered
        and same_scan.strict_window is not None
        and same_scan.covered_window is not None
        and same_scan.covered_window.index < same_scan.strict_window.index
    ):
        # When coverage is accepted, preserve the earliest extraction-aligned
        # candidate instead of skipping forward to a later strict duplicate.
        matched = same_scan.covered_window
        quality = "covered"
    else:
        matched = same_scan.strict_window or same_scan.covered_window
        quality = (
            "exact"
            if same_scan.strict_window
            else ("covered" if same_scan.covered_window else "none")
        )
    recovered = False

    if matched is None:
        if same_scan.strict_far:
            matched, quality, recovered = same_scan.strict_far, "exact", True
        elif same_scan.covered_far:
            matched, quality, recovered = same_scan.covered_far, "covered", True

    best_cross_forward: ScoredCandidate | None = None
    cross_strict_forward: ScoredCandidate | None = None
    if include_diagnostics:
        best_cross_forward, cross_strict_forward = _scan_cross_type_forward(
            gold, candidates, cursor, cfg, composite_weights
        )

    if matched is not None:
        new_cursor = matched.index + 1
        result = "matched" if quality == "exact" else "covered"
        reason = (
            f"{'matched' if quality == 'exact' else 'covered'}"
            f"_{'in_later_part' if recovered else 'same_type'}"
        )
        best_for_report = matched
    else:
        new_cursor = cursor
        best_for_report = same_scan.best_forward or same_scan.best_window
        if best_for_report and is_truncated_like(best_for_report.scores, cfg):
            result, reason = "truncated_like", "high_partial_low_length_ratio"
        elif cross_strict_forward:
            result, reason = "type_mismatch", "cross_type_match_without_same_type_match"
        else:
            result, reason = "missing", "no_acceptable_same_type_match"
        quality = "none"

    entry = MatchResult(
        gold_index=gold.index,
        gold_type=gold.statement_type,
        gold_label=gold.label,
        gold_line_number=gold.line_number,
        gold_excerpt=clip_text(gold.content_raw),
        result=result,
        reason=reason,
        match_quality=quality,
        coverage_metrics=build_coverage_metrics(best_for_report, cfg),
        recovered_out_of_window=recovered,
        reference_candidate=scored_to_candidate_report(matched),
        best_same_type_candidate=scored_to_candidate_report(best_for_report),
        best_cross_type_candidate=scored_to_candidate_report(best_cross_forward)
        if include_diagnostics
        else None,
    )

    return entry, new_cursor


def compare_paper(
    gold_statements: list[GoldStatement],
    candidates: list[Candidate],
    cfg: ThresholdConfig,
    lookahead: int,
    selection: SelectionMode = "earliest_acceptable",
    reorder_recovery: bool = False,
    accept_covered: bool = False,
    include_diagnostics: bool = True,
    composite_weights: CompositeWeights | None = None,
) -> list[MatchResult]:
    """Compare one paper's gold statements against one ordered candidate stream."""
    mode: ScanMode = "earliest" if selection == "earliest_acceptable" else "best"
    cursor = 0
    used: set[int] = set()
    results: list[MatchResult] = []

    by_type: dict[str, list[int]] = {}
    for idx, candidate in enumerate(candidates):
        by_type.setdefault(candidate.statement_type, []).append(idx)

    for gold in gold_statements:
        entry, new_cursor = _match_one_statement(
            gold,
            candidates,
            by_type,
            cursor,
            lookahead,
            cfg,
            mode,
            accept_covered,
            include_diagnostics,
            composite_weights,
        )
        if (
            entry.result in ("matched", "covered")
            and entry.reference_candidate is not None
        ):
            used.add(entry.reference_candidate.global_index)
            cursor = new_cursor
        results.append(entry)

    if reorder_recovery:
        results = _apply_reorder_recovery(
            results,
            gold_statements,
            candidates,
            cfg,
            used,
            by_type,
            composite_weights=composite_weights,
        )

    return results
