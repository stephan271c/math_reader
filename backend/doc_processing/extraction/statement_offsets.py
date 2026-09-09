"""Recover raw Markdown spans from prepared statement-search views."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, replace
import math
from typing import Literal

from doc_processing.matching.evidence import TokenEvidence, collect_token_evidence
from doc_processing.matching.numba_dp import align_token_sequences_numba
from doc_processing.matching.tokens import find_token_sequence_matches
from .statement_location_contracts import (
    BoundaryEvidence,
    StatementLocationMethod,
)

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
    fragment_shape: Literal["prefix", "suffix", "internal"] | None = None
    supported_token_count: int = 0
    candidate_precision: float | None = None

    @property
    def is_fragment(self) -> bool:
        return self.fragment_shape is not None


@dataclass(frozen=True, slots=True)
class StatementSemiGlobalAlignment:
    """One whole-query alignment into a candidate substring."""

    token_start: int
    token_end: int
    supported_pairs: tuple[tuple[int, int], ...]


StatementRecoveryCandidateTier = Literal[
    "light_exact",
    "token_exact",
    "boundary_exact",
    "two_sided",
    "semi_global",
    "exact_fragment",
    "fuzzy_fragment",
]
ProofRecoverySearchTier = Literal[
    "standard",
    "full_exact",
    "boundary_exact",
    "fuzzy_endpoints",
    "full_fallback",
]


@dataclass(frozen=True, slots=True)
class StatementAlignmentCandidateWindow:
    """One selected rare-anchor window presented to statement alignment."""

    anchor_occurrence_index: int
    token_start: int
    token_end: int
    token_values: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StatementAlignmentWindowSelection:
    """Selected candidate windows and the production support facts they share."""

    windows: tuple[StatementAlignmentCandidateWindow, ...]
    anchor_count: int = 0
    minimum_group_support: int = 0


@dataclass(frozen=True, slots=True)
class StatementRecoverySupportedIsland:
    """One ordered, locally connected support island in an alignment group."""

    span: tuple[int, int]
    source_token_span: tuple[int, int]
    query_token_span: tuple[int, int]
    supported_pairs: tuple[tuple[int, int], ...]
    source_order: int


@dataclass(frozen=True, slots=True)
class StatementRecoveryAlignmentGroup:
    """A proportional identity and ordered children for one source alignment."""

    identity: tuple[int, int]
    span: tuple[int, int]
    source_token_span: tuple[int, int]
    supported_islands: tuple[StatementRecoverySupportedIsland, ...]


@dataclass(frozen=True, slots=True)
class StatementRecoveryCandidate:
    """Typed location evidence retained for statement or proof assignment."""

    span: tuple[int, int]
    method: StatementLocationMethod
    start_evidence: BoundaryEvidence
    end_evidence: BoundaryEvidence
    token_evidence: TokenEvidence
    strategy: str
    tier: StatementRecoveryCandidateTier
    document_start: int
    fragment_shape: Literal["prefix", "suffix", "internal"] | None = None
    supported_token_count: int = 0
    candidate_precision: float | None = None
    alignment_group: StatementRecoveryAlignmentGroup | None = None
    supported_island_index: int | None = None
    tier_truncated: bool = False

    @property
    def is_fragment(self) -> bool:
        return self.fragment_shape is not None

    @property
    def source_span(self) -> tuple[int, int]:
        return self.span

    @property
    def document_span(self) -> tuple[int, int]:
        return (
            self.document_start + self.span[0],
            self.document_start + self.span[1],
        )

    @property
    def has_partial_boundary(self) -> bool:
        return self.method in {"bounded_one_sided", "weak_interval"}

    @property
    def alignment_group_id(self) -> tuple[int, int] | None:
        return self.alignment_group.identity if self.alignment_group else None

    @property
    def supported_island(self) -> StatementRecoverySupportedIsland | None:
        if self.alignment_group is None or self.supported_island_index is None:
            return None
        return self.alignment_group.supported_islands[self.supported_island_index]


@dataclass(frozen=True, slots=True)
class StatementRecoveryCandidateResult:
    """All candidate alternatives plus the exact tiers whose work was capped."""

    candidates: tuple[StatementRecoveryCandidate, ...]
    truncated_tiers: frozenset[StatementRecoveryCandidateTier] = frozenset()

    @property
    def alternatives(self) -> tuple[StatementRecoveryCandidate, ...]:
        return self.candidates

    @property
    def candidate_truncated(self) -> bool:
        return bool(self.truncated_tiers)


_LONG_PROOF_ENDPOINT_MIN_TOKENS = 128
_PROOF_ENDPOINT_TOKEN_COUNTS = (16, 24)
_PROOF_ENDPOINT_MIN_SUPPORT_RATIO = 0.50
_PROOF_ENDPOINT_MIN_LENGTH_RATIO = 0.50
_PROOF_ENDPOINT_MAX_LENGTH_RATIO = 1.50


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
    fragment_prefix, _separator, raw_count = strategy.rpartition("_")
    if fragment_prefix.startswith("exact_fragment_") and raw_count.isdigit():
        return 3, int(raw_count)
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


_MIN_EXACT_FRAGMENT_TOKENS = 6


def enumerate_exact_fragment_span_matches(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    start_at: int = 0,
    end_at: int | None = None,
) -> tuple[StatementRecoverySpanMatch, ...]:
    """Enumerate maximal tight prefix, suffix, and internal token fragments.

    These matches deliberately exclude a complete query occurrence. Each raw
    span starts at the first supported Markdown token and ends at the last, so
    punctuation or paragraph material outside the exact token run is never
    silently included in fragment evidence.
    """

    query_values = query.token_values
    if len(query_values) <= _MIN_EXACT_FRAGMENT_TOKENS:
        return ()
    raw_start, raw_end = _clamped_bounds(scope, start_at, end_at)
    if raw_start >= raw_end:
        return ()
    token_start, token_end = scope.token_range(raw_start, raw_end)
    if token_start >= token_end:
        return ()

    runs: dict[tuple[int, int, str], StatementRecoverySpanMatch] = {}
    for query_start, value in enumerate(query_values):
        for source_start in scope.posting_positions(
            value,
            start_token=token_start,
            end_token=token_end,
        ):
            # Only the leftmost equal pair on a diagonal can start a maximal
            # run. Interior seeds need no extension or deduplication.
            if (
                query_start > 0
                and source_start > token_start
                and query_values[query_start - 1]
                == scope.token_values[source_start - 1]
            ):
                continue
            left_query = query_start
            left_source = source_start

            right_query = query_start + 1
            right_source = source_start + 1
            while (
                right_query < len(query_values)
                and right_source < token_end
                and query_values[right_query] == scope.token_values[right_source]
            ):
                right_query += 1
                right_source += 1

            support_count = right_query - left_query
            if support_count < _MIN_EXACT_FRAGMENT_TOKENS or support_count == len(
                query_values
            ):
                continue
            shape: Literal["prefix", "suffix", "internal"]
            if left_query == 0:
                shape = "prefix"
            elif right_query == len(query_values):
                shape = "suffix"
            else:
                shape = "internal"
            span = scope.raw_span_for_token_range(left_source, right_source)
            if not (
                raw_start <= span[0] < span[1] <= raw_end
                and _has_token_boundaries(scope.raw_text, *span)
            ):
                continue
            candidate = StatementRecoverySpanMatch(
                span=span,
                strategy=f"exact_fragment_{shape}_{support_count}",
                is_prefix_fallback=True,
                fragment_shape=shape,
                supported_token_count=support_count,
                candidate_precision=1.0,
            )
            key = (span[0], span[1], shape)
            current = runs.get(key)
            if current is None or _strategy_rank(candidate.strategy) > _strategy_rank(
                current.strategy
            ):
                runs[key] = candidate

    return tuple(
        sorted(
            runs.values(),
            key=lambda item: (
                -_strategy_rank(item.strategy)[1],
                item.span[0],
                item.span[1],
                item.strategy,
            ),
        )
    )


def align_token_sequences_semi_global(
    query: tuple[str, ...],
    candidate: tuple[str, ...],
) -> StatementSemiGlobalAlignment | None:
    """Align a whole query into one candidate substring with free outer edges."""

    alignment = align_token_sequences_numba(query, candidate)
    if alignment is None:
        return None
    start, end, supported_pairs = alignment
    return StatementSemiGlobalAlignment(
        token_start=start,
        token_end=end,
        supported_pairs=supported_pairs,
    )


def _alignment_support_islands(
    alignment: StatementSemiGlobalAlignment,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    islands: list[list[tuple[int, int]]] = []
    for pair in alignment.supported_pairs:
        if not islands:
            islands.append([pair])
            continue
        previous_query, previous_candidate = islands[-1][-1]
        if pair[0] - previous_query <= 2 and pair[1] - previous_candidate <= 2:
            islands[-1].append(pair)
        else:
            islands.append([pair])
    return tuple(tuple(island) for island in islands)


def _boundary_evidence_for_strategy(
    strategy: str,
) -> tuple[BoundaryEvidence, BoundaryEvidence, StatementLocationMethod]:
    if strategy == "direct":
        return "raw_exact", "raw_exact", "exact_raw"
    if strategy == "case_insensitive_direct":
        return (
            "case_insensitive_exact",
            "case_insensitive_exact",
            "exact_normalized",
        )
    if strategy == "compact_whitespace":
        return "whitespace_exact", "whitespace_exact", "exact_normalized"
    if strategy == "normalized_full":
        return "normalized_token", "normalized_token", "exact_normalized"
    if strategy.startswith(("exact_fragment_", "fuzzy_fragment_")):
        if "_prefix_" in strategy:
            return "ordered_alignment", "matched_interval", "weak_interval"
        if "_suffix_" in strategy:
            return "matched_interval", "ordered_alignment", "weak_interval"
        return "ordered_alignment", "ordered_alignment", "weak_interval"
    return "prefix_anchor", "matched_interval", "weak_interval"


def statement_recovery_candidate_from_match(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    match: StatementRecoverySpanMatch,
    *,
    tier: StatementRecoveryCandidateTier,
    token_evidence: TokenEvidence | None = None,
    tier_truncated: bool = False,
    alignment_group: StatementRecoveryAlignmentGroup | None = None,
    supported_island_index: int | None = None,
    search_context: PreparedStatementSearchContext | None = None,
) -> StatementRecoveryCandidate:
    start_evidence, end_evidence, method = _boundary_evidence_for_strategy(
        match.strategy
    )
    return StatementRecoveryCandidate(
        span=match.span,
        method=method,
        start_evidence=start_evidence,
        end_evidence=end_evidence,
        token_evidence=(
            token_evidence
            if token_evidence is not None
            else (
                search_context.token_evidence.collect(
                    query.token_values,
                    scope.token_values_in(*match.span),
                )
                if search_context is not None
                else collect_token_evidence(
                    query.token_values,
                    scope.token_values_in(*match.span),
                )
            )
        ),
        strategy=match.strategy,
        tier=tier,
        document_start=scope.document_start,
        fragment_shape=match.fragment_shape,
        supported_token_count=match.supported_token_count,
        candidate_precision=match.candidate_precision,
        alignment_group=alignment_group,
        supported_island_index=supported_island_index,
        tier_truncated=tier_truncated,
    )


def _alignment_group(
    scope: PreparedStatementSearchScope,
    alignment: StatementSemiGlobalAlignment,
    *,
    window_start: int,
) -> StatementRecoveryAlignmentGroup:
    token_start = window_start + alignment.token_start
    token_end = window_start + alignment.token_end
    children: list[StatementRecoverySupportedIsland] = []
    for source_order, island in enumerate(_alignment_support_islands(alignment)):
        first_query, first_candidate = island[0]
        last_query, last_candidate = island[-1]
        island_token_start = window_start + first_candidate
        island_token_end = window_start + last_candidate + 1
        children.append(
            StatementRecoverySupportedIsland(
                span=scope.raw_span_for_token_range(
                    island_token_start, island_token_end
                ),
                source_token_span=(island_token_start, island_token_end),
                query_token_span=(first_query, last_query + 1),
                supported_pairs=tuple(
                    (query_index, window_start + candidate_index)
                    for query_index, candidate_index in island
                ),
                source_order=source_order,
            )
        )
    return StatementRecoveryAlignmentGroup(
        identity=(token_start, token_end),
        span=scope.raw_span_for_token_range(token_start, token_end),
        source_token_span=(token_start, token_end),
        supported_islands=tuple(children),
    )


def _converged_proof_endpoint_alignment(
    query: tuple[str, ...],
    candidate: tuple[str, ...],
) -> StatementSemiGlobalAlignment | None:
    """Locate a long proof by convergent prefix/suffix alignments."""

    if len(query) < _LONG_PROOF_ENDPOINT_MIN_TOKENS:
        return None
    alignments: list[
        tuple[StatementSemiGlobalAlignment, StatementSemiGlobalAlignment]
    ] = []
    spans: list[tuple[int, int]] = []
    for token_count in _PROOF_ENDPOINT_TOKEN_COUNTS:
        prefix = align_token_sequences_semi_global(
            query[:token_count],
            candidate,
        )
        suffix = align_token_sequences_semi_global(
            query[-token_count:],
            candidate,
        )
        minimum_support = math.ceil(token_count * _PROOF_ENDPOINT_MIN_SUPPORT_RATIO)
        if (
            prefix is None
            or suffix is None
            or prefix.token_start >= suffix.token_end
            or len(prefix.supported_pairs) < minimum_support
            or len(suffix.supported_pairs) < minimum_support
        ):
            return None
        alignments.append((prefix, suffix))
        spans.append((prefix.token_start, suffix.token_end))

    if spans[0] != spans[1]:
        return None
    token_start, token_end = spans[0]
    span_length = token_end - token_start
    if not (
        math.ceil(len(query) * _PROOF_ENDPOINT_MIN_LENGTH_RATIO)
        <= span_length
        <= math.floor(len(query) * _PROOF_ENDPOINT_MAX_LENGTH_RATIO)
    ):
        return None

    prefix, suffix = alignments[-1]
    suffix_query_start = len(query) - _PROOF_ENDPOINT_TOKEN_COUNTS[-1]
    supported_pairs = (
        *prefix.supported_pairs,
        *(
            (suffix_query_start + query_index, candidate_index)
            for query_index, candidate_index in suffix.supported_pairs
        ),
    )
    return StatementSemiGlobalAlignment(
        token_start=token_start,
        token_end=token_end,
        supported_pairs=tuple(supported_pairs),
    )


def _proof_endpoint_candidate(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    window_start: int,
    window_values: tuple[str, ...],
    minimum_group_support: int,
    truncated: bool,
    search_context: PreparedStatementSearchContext | None,
) -> StatementRecoveryCandidate | None:
    alignment = _converged_proof_endpoint_alignment(
        query.token_values,
        window_values,
    )
    if alignment is None:
        return None
    group = _alignment_group(scope, alignment, window_start=window_start)
    group_values = scope.token_values[
        group.source_token_span[0] : group.source_token_span[1]
    ]
    evidence = (
        search_context.token_evidence.collect(query.token_values, group_values)
        if search_context is not None
        else collect_token_evidence(query.token_values, group_values)
    )
    if evidence.ordered_match_count < minimum_group_support:
        return None
    return StatementRecoveryCandidate(
        span=group.span,
        method="aligned_two_sided",
        start_evidence="prefix_anchor",
        end_evidence="suffix_anchor",
        token_evidence=evidence,
        strategy="proof_endpoints_16_24",
        tier="semi_global",
        document_start=scope.document_start,
        supported_token_count=evidence.ordered_match_count,
        candidate_precision=evidence.candidate_precision,
        alignment_group=group,
        tier_truncated=truncated,
    )


def select_statement_alignment_windows(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    start_at: int = 0,
    end_at: int | None = None,
    max_candidates: int = 256,
) -> StatementAlignmentWindowSelection:
    """Select the production rare-anchor windows eligible for alignment."""

    query_values = query.token_values
    if len(query_values) < 3 or not scope.token_values or max_candidates < 1:
        return StatementAlignmentWindowSelection(())
    raw_start, raw_end = _clamped_bounds(scope, start_at, end_at)
    token_start, token_end = scope.token_range(raw_start, raw_end)
    if token_start >= token_end:
        return StatementAlignmentWindowSelection(())
    anchor_options = [
        (len(positions), query_index, positions)
        for query_index, value in enumerate(query_values)
        if (
            positions := scope.posting_positions(
                value,
                start_token=token_start,
                end_token=token_end,
            )
        )
    ]
    if not anchor_options:
        return StatementAlignmentWindowSelection(())
    _count, query_anchor_index, anchor_indices = min(anchor_options)
    slack = max(8, len(query_values) // 2)
    query_counts = Counter(query_values)
    minimum_group_support = max(3, math.ceil(len(query_values) * 0.45))
    minimum_fragment_support = min(
        8,
        max(6, math.ceil(len(query_values) * 0.20)),
    )
    minimum_alignment_support = (
        min(minimum_group_support, minimum_fragment_support)
        if len(query_values) >= _MIN_EXACT_FRAGMENT_TOKENS
        else minimum_group_support
    )
    seen_windows: set[tuple[int, int]] = set()
    windows: list[StatementAlignmentCandidateWindow] = []
    for occurrence_index, anchor_index in enumerate(anchor_indices[:max_candidates]):
        window_start = max(
            token_start,
            anchor_index - query_anchor_index - slack,
        )
        window_end = min(
            token_end,
            window_start + len(query_values) * 2 + slack * 2,
        )
        if (window_start, window_end) in seen_windows:
            continue
        seen_windows.add((window_start, window_end))
        window_values = scope.token_values[window_start:window_end]
        window_overlap = sum((query_counts & Counter(window_values)).values())
        if window_overlap < minimum_alignment_support:
            continue
        windows.append(
            StatementAlignmentCandidateWindow(
                anchor_occurrence_index=occurrence_index,
                token_start=window_start,
                token_end=window_end,
                token_values=window_values,
            )
        )
    return StatementAlignmentWindowSelection(
        windows=tuple(windows),
        anchor_count=len(anchor_indices),
        minimum_group_support=minimum_group_support,
    )


def _enumerate_approximate_candidates(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    start_at: int,
    end_at: int | None,
    max_candidates: int,
    search_context: PreparedStatementSearchContext | None,
    selected_tiers: frozenset[StatementRecoveryCandidateTier],
    require_proof_endpoints: bool,
) -> StatementRecoveryCandidateResult:
    query_values = query.token_values
    selection = select_statement_alignment_windows(
        scope,
        query,
        start_at=start_at,
        end_at=end_at,
        max_candidates=max_candidates,
    )
    truncated = selection.anchor_count > max_candidates
    truncated_tiers: frozenset[StatementRecoveryCandidateTier] = (
        selected_tiers & frozenset({"semi_global", "fuzzy_fragment"})
        if truncated
        else frozenset()
    )
    if not selection.windows:
        return StatementRecoveryCandidateResult(
            (),
            truncated_tiers=truncated_tiers,
        )
    seen_groups: set[tuple[int, int]] = set()
    candidates: list[StatementRecoveryCandidate] = []
    query_counts = Counter(query_values)
    minimum_group_support = selection.minimum_group_support
    minimum_fragment_support = min(8, max(6, math.ceil(len(query_values) * 0.20)))
    for window in selection.windows:
        window_start = window.token_start
        window_values = window.token_values
        if require_proof_endpoints:
            endpoint_candidate = _proof_endpoint_candidate(
                scope,
                query,
                window_start=window_start,
                window_values=window_values,
                minimum_group_support=minimum_group_support,
                truncated=truncated,
                search_context=search_context,
            )
            if endpoint_candidate is not None:
                if endpoint_candidate.alignment_group_id not in seen_groups:
                    assert endpoint_candidate.alignment_group_id is not None
                    seen_groups.add(endpoint_candidate.alignment_group_id)
                    candidates.append(endpoint_candidate)
            continue
        group_key = (
            scope.scope_id,
            scope.document_start,
            scope.raw_text,
            scope.profile_id,
            query.profile_id,
            query_values,
            window.token_start,
            window.token_end,
        )
        groups = (
            search_context.statement_alignment_groups
            if search_context is not None
            else {}
        )
        if group_key not in groups:
            alignment = align_token_sequences_semi_global(query_values, window_values)
            groups[group_key] = (
                _alignment_group(scope, alignment, window_start=window_start)
                if alignment is not None
                else None
            )
        group = groups[group_key]
        if group is None:
            continue
        if group.identity in seen_groups:
            continue
        seen_groups.add(group.identity)
        group_values = scope.token_values[
            group.source_token_span[0] : group.source_token_span[1]
        ]
        group_overlap = sum((query_counts & Counter(group_values)).values())
        if (
            group_overlap >= minimum_group_support
            and group_overlap / len(group_values) >= 0.30
        ):
            evidence = (
                search_context.token_evidence.collect(query_values, group_values)
                if search_context is not None
                else collect_token_evidence(query_values, group_values)
            )
        else:
            evidence = None
        if (
            "semi_global" in selected_tiers
            and evidence is not None
            and evidence.ordered_match_count >= minimum_group_support
        ):
            supported_query_indices = {
                query_index
                for island in group.supported_islands
                for query_index, _source_index in island.supported_pairs
            }
            first_supported = 0 in supported_query_indices
            last_supported = len(query_values) - 1 in supported_query_indices
            candidates.append(
                StatementRecoveryCandidate(
                    span=group.span,
                    method=(
                        "aligned_two_sided"
                        if first_supported and last_supported
                        else "weak_interval"
                    ),
                    start_evidence=(
                        "ordered_alignment" if first_supported else "matched_interval"
                    ),
                    end_evidence=(
                        "ordered_alignment" if last_supported else "matched_interval"
                    ),
                    token_evidence=evidence,
                    strategy="semi_global",
                    tier="semi_global",
                    document_start=scope.document_start,
                    supported_token_count=evidence.ordered_match_count,
                    candidate_precision=evidence.candidate_precision,
                    alignment_group=group,
                    tier_truncated=truncated,
                )
            )

        if (
            "fuzzy_fragment" not in selected_tiers
            or len(query_values) < _MIN_EXACT_FRAGMENT_TOKENS
        ):
            continue
        for island_index, island in enumerate(group.supported_islands):
            if len(island.supported_pairs) < minimum_fragment_support:
                continue
            island_values = scope.token_values[
                island.source_token_span[0] : island.source_token_span[1]
            ]
            # Contiguous equality belongs to the cheaper exact-fragment tier.
            if len(island_values) == len(island.supported_pairs):
                continue
            island_overlap = sum((query_counts & Counter(island_values)).values())
            if (
                island_overlap < minimum_fragment_support
                or island_overlap / len(island_values) < 0.85
            ):
                continue
            island_evidence = (
                search_context.token_evidence.collect(query_values, island_values)
                if search_context is not None
                else collect_token_evidence(query_values, island_values)
            )
            if (
                island_evidence.candidate_precision < 0.85
                or island_evidence.ordered_match_count < minimum_fragment_support
            ):
                continue
            first_query = island.query_token_span[0]
            last_query = island.query_token_span[1] - 1
            shape: Literal["prefix", "suffix", "internal"]
            if first_query == 0:
                shape = "prefix"
            elif last_query == len(query_values) - 1:
                shape = "suffix"
            else:
                shape = "internal"
            candidates.append(
                StatementRecoveryCandidate(
                    span=island.span,
                    method="weak_interval",
                    start_evidence=(
                        "ordered_alignment" if shape != "suffix" else "matched_interval"
                    ),
                    end_evidence=(
                        "ordered_alignment" if shape != "prefix" else "matched_interval"
                    ),
                    token_evidence=island_evidence,
                    strategy=(
                        f"fuzzy_fragment_{shape}_{island_evidence.ordered_match_count}"
                    ),
                    tier="fuzzy_fragment",
                    document_start=scope.document_start,
                    fragment_shape=shape,
                    supported_token_count=island_evidence.ordered_match_count,
                    candidate_precision=island_evidence.candidate_precision,
                    alignment_group=group,
                    supported_island_index=island_index,
                    tier_truncated=truncated,
                )
            )
    return StatementRecoveryCandidateResult(
        candidates=tuple(candidates),
        truncated_tiers=truncated_tiers,
    )


def enumerate_two_sided_recovery_candidates(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    start_at: int = 0,
    end_at: int | None = None,
    search_context: PreparedStatementSearchContext | None = None,
) -> tuple[StatementRecoveryCandidate, ...]:
    """Enumerate complete candidates bounded by exact prefix/suffix anchors."""

    query_values = query.token_values
    if len(query_values) < 7 or not scope.token_values:
        return ()
    raw_start, raw_end = _clamped_bounds(scope, start_at, end_at)
    token_start, token_end = scope.token_range(raw_start, raw_end)
    candidates: list[StatementRecoveryCandidate] = []
    seen_token_spans: set[tuple[int, int]] = set()
    query_counts = Counter(query_values)
    for anchor_count in (8, 6, 4, 3):
        if len(query_values) < anchor_count * 2 + 1:
            continue
        prefix_matches = find_token_sequence_matches(
            scope.token_values,
            query_values[:anchor_count],
            start_token=token_start,
            end_token=token_end,
        )
        suffix_matches = find_token_sequence_matches(
            scope.token_values,
            query_values[-anchor_count:],
            start_token=token_start,
            end_token=token_end,
        )
        suffix_starts = [start for start, _end in suffix_matches]
        for prefix_start, prefix_end in prefix_matches:
            first_suffix = bisect_left(suffix_starts, prefix_end)
            last_suffix = bisect_right(
                suffix_starts,
                prefix_start + len(query_values) * 3 + 24 - anchor_count,
            )
            for suffix_index in range(first_suffix, last_suffix):
                suffix_start, suffix_end = suffix_matches[suffix_index]
                token_span = (prefix_start, suffix_end)
                if token_span in seen_token_spans:
                    continue
                seen_token_spans.add(token_span)
                span = scope.raw_span_for_token_range(*token_span)
                candidate_values = scope.token_values[prefix_start:suffix_end]
                minimum_support = max(
                    anchor_count * 2,
                    math.ceil(len(query_values) * 0.55),
                )
                overlap = sum((query_counts & Counter(candidate_values)).values())
                if overlap < minimum_support:
                    continue
                evidence = (
                    search_context.token_evidence.collect(
                        query_values,
                        candidate_values,
                    )
                    if search_context is not None
                    else collect_token_evidence(query_values, candidate_values)
                )
                if evidence.ordered_match_count < minimum_support:
                    continue
                prefix_pairs = tuple(
                    (index, prefix_start + index) for index in range(anchor_count)
                )
                suffix_query_start = len(query_values) - anchor_count
                suffix_pairs = tuple(
                    (suffix_query_start + index, suffix_start + index)
                    for index in range(anchor_count)
                )
                islands = (
                    StatementRecoverySupportedIsland(
                        span=scope.raw_span_for_token_range(prefix_start, prefix_end),
                        source_token_span=(prefix_start, prefix_end),
                        query_token_span=(0, anchor_count),
                        supported_pairs=prefix_pairs,
                        source_order=0,
                    ),
                    StatementRecoverySupportedIsland(
                        span=scope.raw_span_for_token_range(suffix_start, suffix_end),
                        source_token_span=(suffix_start, suffix_end),
                        query_token_span=(suffix_query_start, len(query_values)),
                        supported_pairs=suffix_pairs,
                        source_order=1,
                    ),
                )
                candidates.append(
                    StatementRecoveryCandidate(
                        span=span,
                        method="aligned_two_sided",
                        start_evidence="prefix_anchor",
                        end_evidence="suffix_anchor",
                        token_evidence=evidence,
                        strategy=f"two_sided_{anchor_count}",
                        tier="two_sided",
                        document_start=scope.document_start,
                        supported_token_count=evidence.ordered_match_count,
                        candidate_precision=evidence.candidate_precision,
                        alignment_group=StatementRecoveryAlignmentGroup(
                            identity=token_span,
                            span=span,
                            source_token_span=token_span,
                            supported_islands=islands,
                        ),
                    )
                )
        if candidates:
            break
    return tuple(candidates)


_CANDIDATE_TIER_ORDER: dict[StatementRecoveryCandidateTier, int] = {
    "light_exact": 0,
    "token_exact": 1,
    "boundary_exact": 2,
    "two_sided": 3,
    "semi_global": 4,
    "exact_fragment": 5,
    "fuzzy_fragment": 6,
}


def enumerate_statement_recovery_candidates(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    start_at: int = 0,
    end_at: int | None = None,
    max_approximate_candidates: int = 256,
    tiers: frozenset[StatementRecoveryCandidateTier] | None = None,
    search_context: PreparedStatementSearchContext | None = None,
) -> StatementRecoveryCandidateResult:
    """Prepare every shared evidence tier without applying consumer policy.

    The result deliberately retains alternatives. Statement monotonicity and
    proof ownership are assignment concerns and do not belong in this layer.
    """

    selected_tiers = frozenset(_CANDIDATE_TIER_ORDER) if tiers is None else tiers
    candidates: list[StatementRecoveryCandidate] = []
    both_exact_profiles = {"light_exact", "token_exact"}.issubset(selected_tiers)
    if both_exact_profiles:
        candidates.extend(
            statement_recovery_candidate_from_match(
                scope,
                query,
                match,
                tier=(
                    "token_exact"
                    if match.strategy == "normalized_full"
                    else "light_exact"
                ),
                search_context=search_context,
            )
            for match in enumerate_full_exact_span_matches(
                scope,
                query,
                start_at=start_at,
                end_at=end_at,
            )
        )
    elif "light_exact" in selected_tiers:
        candidates.extend(
            statement_recovery_candidate_from_match(
                scope,
                query,
                match,
                tier="light_exact",
                search_context=search_context,
            )
            for match in enumerate_light_exact_span_matches(
                scope,
                query,
                start_at=start_at,
                end_at=end_at,
            )
        )
    if "token_exact" in selected_tiers and not both_exact_profiles:
        candidates.extend(
            statement_recovery_candidate_from_match(
                scope,
                query,
                match,
                tier="token_exact",
                search_context=search_context,
            )
            for match in enumerate_offset_token_exact_span_matches(
                scope,
                query,
                start_at=start_at,
                end_at=end_at,
            )
        )
    if "two_sided" in selected_tiers:
        candidates.extend(
            enumerate_two_sided_recovery_candidates(
                scope,
                query,
                start_at=start_at,
                end_at=end_at,
                search_context=search_context,
            )
        )
    if "exact_fragment" in selected_tiers:
        candidates.extend(
            statement_recovery_candidate_from_match(
                scope,
                query,
                match,
                tier="exact_fragment",
                search_context=search_context,
            )
            for match in enumerate_exact_fragment_span_matches(
                scope,
                query,
                start_at=start_at,
                end_at=end_at,
            )
        )
    approximate_tiers = selected_tiers & frozenset({"semi_global", "fuzzy_fragment"})
    approximate = StatementRecoveryCandidateResult(())
    if approximate_tiers:
        approximate = _enumerate_approximate_candidates(
            scope,
            query,
            start_at=start_at,
            end_at=end_at,
            max_candidates=max_approximate_candidates,
            search_context=search_context,
            selected_tiers=approximate_tiers,
            require_proof_endpoints=False,
        )
        candidates.extend(
            candidate
            for candidate in approximate.candidates
            if candidate.tier in approximate_tiers
        )
    candidates.sort(
        key=lambda candidate: (
            _CANDIDATE_TIER_ORDER[candidate.tier],
            candidate.span[0],
            candidate.span[1],
            candidate.strategy,
        )
    )
    return StatementRecoveryCandidateResult(
        candidates=tuple(candidates),
        truncated_tiers=approximate.truncated_tiers & approximate_tiers,
    )


def _select_proof_recovery_candidates(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    start_at: int = 0,
    end_at: int | None = None,
    max_approximate_candidates: int = 256,
    search_context: PreparedStatementSearchContext | None = None,
) -> tuple[ProofRecoverySearchTier, StatementRecoveryCandidateResult]:
    # Standalone callers also share full/fuzzy-fallback window alignments for
    # the lifetime of this proof search.
    search_context = search_context or PreparedStatementSearchContext()
    if len(query.token_values) < _LONG_PROOF_ENDPOINT_MIN_TOKENS:
        return (
            "standard",
            enumerate_statement_recovery_candidates(
                scope,
                query,
                start_at=start_at,
                end_at=end_at,
                max_approximate_candidates=max_approximate_candidates,
                search_context=search_context,
            ),
        )

    exact = enumerate_statement_recovery_candidates(
        scope,
        query,
        start_at=start_at,
        end_at=end_at,
        tiers=frozenset({"light_exact", "token_exact"}),
        search_context=search_context,
    )
    if exact.candidates:
        return "full_exact", exact

    boundary_candidates = tuple(
        replace(
            candidate,
            tier="boundary_exact",
            strategy=candidate.strategy.replace("two_sided_", "boundary_exact_"),
        )
        for candidate in enumerate_two_sided_recovery_candidates(
            scope,
            query,
            start_at=start_at,
            end_at=end_at,
            search_context=search_context,
        )
    )
    if boundary_candidates:
        return "boundary_exact", StatementRecoveryCandidateResult(boundary_candidates)

    endpoint_candidates = _enumerate_approximate_candidates(
        scope,
        query,
        start_at=start_at,
        end_at=end_at,
        max_candidates=max_approximate_candidates,
        search_context=search_context,
        selected_tiers=frozenset({"semi_global"}),
        require_proof_endpoints=True,
    )
    if endpoint_candidates.candidates:
        return "fuzzy_endpoints", endpoint_candidates
    complete = enumerate_statement_recovery_candidates(
        scope,
        query,
        start_at=start_at,
        end_at=end_at,
        max_approximate_candidates=max_approximate_candidates,
        tiers=frozenset({"semi_global"}),
        search_context=search_context,
    )
    if complete.candidates:
        return "full_fallback", complete

    return (
        "full_fallback",
        enumerate_statement_recovery_candidates(
            scope,
            query,
            start_at=start_at,
            end_at=end_at,
            max_approximate_candidates=max_approximate_candidates,
            tiers=frozenset({"exact_fragment", "fuzzy_fragment"}),
            search_context=search_context,
        ),
    )


def classify_proof_recovery_search_tier(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    start_at: int = 0,
    end_at: int | None = None,
    max_approximate_candidates: int = 256,
) -> ProofRecoverySearchTier:
    """Classify a proof with the selected production tier policy."""

    tier, _result = _select_proof_recovery_candidates(
        scope,
        query,
        start_at=start_at,
        end_at=end_at,
        max_approximate_candidates=max_approximate_candidates,
    )
    return tier


def enumerate_proof_recovery_candidates(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    start_at: int = 0,
    end_at: int | None = None,
    max_approximate_candidates: int = 256,
    search_context: PreparedStatementSearchContext | None = None,
) -> StatementRecoveryCandidateResult:
    """Recover proofs with exact boundaries before content-wide fallback work.

    The long-proof tier order is an empirically accepted best-effort policy:
    exact content, exact boundaries, converged endpoints, complete alignment,
    then fragments. Its boundary and endpoint shortcuts deliberately trade
    adversarial completeness for bounded work and must remain in this order.
    """

    _tier, result = _select_proof_recovery_candidates(
        scope,
        query,
        start_at=start_at,
        end_at=end_at,
        max_approximate_candidates=max_approximate_candidates,
        search_context=search_context,
    )
    return result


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


__all__ = [
    "ProofRecoverySearchTier",
    "StatementAlignmentCandidateWindow",
    "StatementAlignmentWindowSelection",
    "StatementRecoveryAlignmentGroup",
    "StatementRecoveryCandidate",
    "StatementRecoveryCandidateResult",
    "StatementRecoveryCandidateTier",
    "StatementRecoverySpanMatch",
    "StatementRecoverySupportedIsland",
    "StatementSemiGlobalAlignment",
    "align_token_sequences_semi_global",
    "classify_proof_recovery_search_tier",
    "enumerate_exact_fragment_span_matches",
    "enumerate_full_exact_span_matches",
    "enumerate_light_exact_span_matches",
    "enumerate_offset_token_exact_span_matches",
    "enumerate_prefix_recovery_span_matches",
    "enumerate_proof_recovery_candidates",
    "enumerate_statement_recovery_candidates",
    "enumerate_two_sided_recovery_candidates",
    "select_statement_alignment_windows",
    "statement_recovery_candidate_from_match",
]
