"""Recover raw Markdown spans from prepared statement-search views."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from doc_processing.matching.tokens import find_token_sequence_matches

from .prepared_statement_search import (
    PreparedStatementSearchContext,
    PreparedStatementSearchQuery,
    PreparedStatementSearchScope,
)


@dataclass(frozen=True, slots=True)
class StatementRecoverySpanMatch:
    """A candidate Markdown span and the evidence tier that produced it."""

    span: tuple[int, int]
    strategy: str
    is_prefix_fallback: bool


_STRATEGY_RANK = {
    "direct": 7,
    "case_insensitive_direct": 6,
    "compact_whitespace": 5,
    "normalized_full": 4,
}


def _strategy_rank(strategy: str) -> tuple[int, int]:
    fixed = _STRATEGY_RANK.get(strategy)
    if fixed is not None:
        return fixed, 0
    prefix, _separator, raw_count = strategy.rpartition("_")
    if prefix == "word_prefix" and raw_count.isdigit():
        return 3, int(raw_count)
    if prefix == "char_prefix" and raw_count.isdigit():
        return 2, int(raw_count)
    return 0, 0


def _is_token_char(char: str) -> bool:
    return char.isalnum() or char == "_"


def _has_token_boundaries(text: str, start: int, end: int) -> bool:
    return (start <= 0 or not _is_token_char(text[start - 1])) and (
        end >= len(text) or not _is_token_char(text[end])
    )


def _clamped_bounds(
    scope: PreparedStatementSearchScope,
    start_at: int,
    end_at: int | None,
) -> tuple[int, int]:
    start = max(0, min(start_at, len(scope.raw_text)))
    end = (
        len(scope.raw_text)
        if end_at is None
        else max(0, min(end_at, len(scope.raw_text)))
    )
    return start, end


def _compact_case_sensitive(text: str) -> str:
    return " ".join(text.split())


def _classify_light_match(raw_slice: str, query_text: str) -> str:
    if raw_slice == query_text:
        return "direct"
    if raw_slice.casefold() == query_text.casefold():
        return "case_insensitive_direct"
    if _compact_case_sensitive(raw_slice) == _compact_case_sensitive(query_text):
        return "compact_whitespace"
    # The shared projection intentionally accepts combined case and whitespace
    # drift.  Whitespace-relaxed evidence is the conservative existing category.
    return "compact_whitespace"


def enumerate_light_exact_span_matches(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    start_at: int = 0,
    end_at: int | None = None,
) -> tuple[StatementRecoverySpanMatch, ...]:
    """Enumerate shared case/whitespace matches without rebuilding the source."""

    needle = query.light_text
    if not needle.strip():
        return ()
    raw_start, raw_end = _clamped_bounds(scope, start_at, end_at)
    if raw_start >= raw_end:
        return ()
    projected_start, projected_end = scope.projected_bounds(raw_start, raw_end)
    matches: dict[tuple[int, int], StatementRecoverySpanMatch] = {}
    cursor = projected_start
    while cursor < projected_end:
        found = scope.light.text.find(needle, cursor, projected_end)
        if found < 0:
            break
        projected_match_end = found + len(needle)
        starts_at_cluster_boundary = (
            found == 0
            or scope.light.raw_starts[found] != scope.light.raw_starts[found - 1]
        )
        ends_at_cluster_boundary = (
            projected_match_end == len(scope.light.text)
            or scope.light.raw_starts[projected_match_end]
            != scope.light.raw_starts[projected_match_end - 1]
        )
        if not starts_at_cluster_boundary or not ends_at_cluster_boundary:
            cursor = found + 1
            continue
        span = scope.light.raw_span(found, projected_match_end)
        if raw_start <= span[0] < span[1] <= raw_end and _has_token_boundaries(
            scope.raw_text, *span
        ):
            raw_slice = scope.raw_text[span[0] : span[1]]
            candidate = StatementRecoverySpanMatch(
                span=span,
                strategy=_classify_light_match(raw_slice, query.raw_text),
                is_prefix_fallback=False,
            )
            current = matches.get(span)
            if current is None or _strategy_rank(candidate.strategy) > _strategy_rank(
                current.strategy
            ):
                matches[span] = candidate
        cursor = found + 1
    return tuple(
        sorted(
            matches.values(),
            key=lambda item: (
                -_strategy_rank(item.strategy)[0],
                item.span[0],
                item.span[1],
            ),
        )
    )


def enumerate_offset_token_exact_span_matches(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    start_at: int = 0,
    end_at: int | None = None,
) -> tuple[StatementRecoverySpanMatch, ...]:
    """Enumerate offset-token equality from prepared token arrays and postings."""

    if not query.token_values:
        return ()
    raw_start, raw_end = _clamped_bounds(scope, start_at, end_at)
    if raw_start >= raw_end:
        return ()
    token_start, token_end = scope.token_range(raw_start, raw_end)
    if token_start >= token_end:
        return ()
    matches: list[StatementRecoverySpanMatch] = []
    for match_start, match_end in find_token_sequence_matches(
        scope.token_values,
        query.token_values,
        start_token=token_start,
        end_token=token_end,
    ):
        span = scope.raw_span_for_token_range(match_start, match_end)
        if _has_token_boundaries(scope.raw_text, *span):
            matches.append(
                StatementRecoverySpanMatch(
                    span=span,
                    strategy="normalized_full",
                    is_prefix_fallback=False,
                )
            )
    return tuple(matches)


def enumerate_full_exact_span_matches(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    start_at: int = 0,
    end_at: int | None = None,
) -> tuple[StatementRecoverySpanMatch, ...]:
    """Enumerate every full occurrence admitted by either exact profile.

    Light-exact evidence is stronger than token-only equivalence.  The two
    projections can give the same raw occurrence slightly different punctuation
    endpoints, so occurrences sharing a raw start retain one deterministic,
    strongest canonical surface.
    """

    candidates = (
        *enumerate_light_exact_span_matches(
            scope,
            query,
            start_at=start_at,
            end_at=end_at,
        ),
        *enumerate_offset_token_exact_span_matches(
            scope,
            query,
            start_at=start_at,
            end_at=end_at,
        ),
    )
    by_span: dict[tuple[int, int], StatementRecoverySpanMatch] = {}
    for candidate in candidates:
        current = by_span.get(candidate.span)
        if current is None or _strategy_rank(candidate.strategy) > _strategy_rank(
            current.strategy
        ):
            by_span[candidate.span] = candidate

    by_occurrence: dict[tuple[str, int, int], StatementRecoverySpanMatch] = {}
    for candidate in by_span.values():
        token_start = bisect_left(scope.token_starts, candidate.span[0])
        token_end = bisect_right(scope.token_ends, candidate.span[1])
        occurrence_key = (
            ("tokens", token_start, token_end)
            if token_start < token_end
            else ("raw", *candidate.span)
        )
        current = by_occurrence.get(occurrence_key)
        candidate_key = (
            _strategy_rank(candidate.strategy),
            candidate.span[1] - candidate.span[0],
            -candidate.span[1],
        )
        current_key = (
            (
                _strategy_rank(current.strategy),
                current.span[1] - current.span[0],
                -current.span[1],
            )
            if current is not None
            else None
        )
        if current_key is None or candidate_key > current_key:
            by_occurrence[occurrence_key] = candidate
    return tuple(
        sorted(
            by_occurrence.values(),
            key=lambda candidate: (candidate.span[0], candidate.span[1]),
        )
    )


@dataclass(frozen=True, slots=True)
class _StatementRecoveryCandidate:
    text: str
    strategy: str


def _statement_recovery_candidates(
    query: PreparedStatementSearchQuery,
) -> tuple[_StatementRecoveryCandidate, ...]:
    compact = _compact_case_sensitive(query.raw_text)
    if not compact:
        return ()
    candidates: list[_StatementRecoveryCandidate] = []
    words = compact.split()
    for count in (24, 16, 12, 8):
        if len(words) > count:
            candidates.append(
                _StatementRecoveryCandidate(
                    text=" ".join(words[:count]), strategy=f"word_prefix_{count}"
                )
            )
    for length in (240, 180, 120, 80, 60):
        eligible = [
            token
            for token in query.offset_tokens.tokens
            if len(_compact_case_sensitive(query.raw_text[: token.raw_end])) <= length
        ]
        if len(compact) > length and eligible:
            whole_token_end = eligible[-1].raw_end
            candidates.append(
                _StatementRecoveryCandidate(
                    text=_compact_case_sensitive(
                        query.raw_text[:whole_token_end]
                    ).rstrip(" ,;:."),
                    strategy=f"char_prefix_{length}",
                )
            )
    unique: list[_StatementRecoveryCandidate] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate.text and candidate.text not in seen:
            seen.add(candidate.text)
            unique.append(candidate)
    return tuple(unique)


def enumerate_prefix_recovery_span_matches(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    context: PreparedStatementSearchContext,
    start_at: int = 0,
    end_at: int | None = None,
) -> tuple[StatementRecoverySpanMatch, ...]:
    """Enumerate lossy prefix anchors as an explicit fallback tier."""

    matches: dict[tuple[int, int], StatementRecoverySpanMatch] = {}
    for recovery in _statement_recovery_candidates(query):
        prefix_query = context.prepare_query(recovery.text)
        for match in enumerate_light_exact_span_matches(
            scope,
            prefix_query,
            start_at=start_at,
            end_at=end_at,
        ):
            candidate = StatementRecoverySpanMatch(
                span=match.span,
                strategy=recovery.strategy,
                is_prefix_fallback=True,
            )
            current = matches.get(candidate.span)
            if current is None or _strategy_rank(candidate.strategy) > _strategy_rank(
                current.strategy
            ):
                matches[candidate.span] = candidate
    return tuple(
        sorted(
            matches.values(),
            key=lambda item: (
                -_strategy_rank(item.strategy)[0],
                -_strategy_rank(item.strategy)[1],
                item.span[0],
                item.span[1],
                item.strategy,
            ),
        )
    )


def enumerate_prepared_statement_recovery_span_matches(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    context: PreparedStatementSearchContext,
    start_at: int = 0,
    end_at: int | None = None,
    include_prefix_fallbacks: bool = True,
) -> tuple[StatementRecoverySpanMatch, ...]:
    """Compatibility union over distinct prepared evidence tiers."""

    by_span: dict[tuple[int, int], StatementRecoverySpanMatch] = {}
    tiers = [
        enumerate_light_exact_span_matches(
            scope, query, start_at=start_at, end_at=end_at
        ),
        enumerate_offset_token_exact_span_matches(
            scope, query, start_at=start_at, end_at=end_at
        ),
    ]
    if include_prefix_fallbacks:
        tiers.append(
            enumerate_prefix_recovery_span_matches(
                scope,
                query,
                context=context,
                start_at=start_at,
                end_at=end_at,
            )
        )
    for tier in tiers:
        for match in tier:
            current = by_span.get(match.span)
            if current is None or _strategy_rank(match.strategy) > _strategy_rank(
                current.strategy
            ):
                by_span[match.span] = match
    return tuple(
        sorted(
            by_span.values(),
            key=lambda item: (
                -_strategy_rank(item.strategy)[0],
                -_strategy_rank(item.strategy)[1],
                item.span[0],
                item.span[1],
                item.strategy,
            ),
        )
    )


def find_prepared_statement_recovery_span_match(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    context: PreparedStatementSearchContext,
    start_at: int = 0,
    end_at: int | None = None,
) -> StatementRecoverySpanMatch | None:
    """Return the best available tier without materializing approximate work."""

    matches = enumerate_light_exact_span_matches(
        scope, query, start_at=start_at, end_at=end_at
    )
    if matches:
        return matches[0]
    matches = enumerate_offset_token_exact_span_matches(
        scope, query, start_at=start_at, end_at=end_at
    )
    if matches:
        return matches[0]
    matches = enumerate_prefix_recovery_span_matches(
        scope,
        query,
        context=context,
        start_at=start_at,
        end_at=end_at,
    )
    if matches:
        return matches[0]
    return None


__all__ = [
    "StatementRecoverySpanMatch",
    "enumerate_full_exact_span_matches",
    "enumerate_light_exact_span_matches",
    "enumerate_offset_token_exact_span_matches",
    "enumerate_prefix_recovery_span_matches",
    "enumerate_prepared_statement_recovery_span_matches",
    "find_prepared_statement_recovery_span_match",
]
