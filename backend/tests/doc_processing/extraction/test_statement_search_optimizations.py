from __future__ import annotations

from itertools import product

import pytest

from doc_processing.extraction import statement_offsets
from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
    PreparedStatementSearchQuery,
    PreparedStatementSearchScope,
)
from doc_processing.extraction.statement_offsets import (
    StatementRecoveryAlignmentGroup,
    StatementRecoveryCandidate,
    StatementRecoverySpanMatch,
    StatementRecoverySupportedIsland,
    enumerate_exact_fragment_span_matches,
    enumerate_two_sided_recovery_candidates,
)
from doc_processing.matching.evidence import collect_token_evidence
from doc_processing.matching.tokens import find_token_sequence_matches


def _occurrences(source, query, start, end):
    """Small exhaustive oracle; deliberately ignores postings and rare anchors."""
    start = max(0, min(start, len(source)))
    end = max(start, min(len(source) if end is None else end, len(source)))
    return [
        (left, right)
        for left in range(start, end)
        for right in range(left + 1, end + 1)
        if tuple(source[left:right]) == tuple(query)
    ]


def test_exact_occurrences_match_exhaustive_bounded_oracle() -> None:
    sequences = [
        values
        for size in range(5)
        for values in product(("alpha", "beta"), repeat=size)
    ]
    queries = [values for values in sequences if len(values) <= 3]
    for source, query in product(sequences, queries):
        for start, end in ((0, None), (-2, 99), (1, 3), (3, 1), (2, 4)):
            assert find_token_sequence_matches(
                source, query, start_token=start, end_token=end
            ) == _occurrences(source, query, start, end), (source, query, start, end)


def _fragment_oracle(scope, query, start, end):
    source = scope.token_values
    target = query.token_values
    first, last = scope.token_range(start, end)
    matches = set()
    # Enumerate equal substrings, then discard those contained in a longer run
    # on the same diagonal. No seed expansion or production fragment helper.
    for left in range(first, last):
        for right in range(left + 6, last + 1):
            for query_left in range(len(target) - (right - left) + 1):
                query_right = query_left + right - left
                if source[left:right] != target[query_left:query_right]:
                    continue
                if query_left == 0 and query_right == len(target):
                    continue
                if left > first and query_left > 0:
                    if source[left - 1] == target[query_left - 1]:
                        continue
                if right < last and query_right < len(target):
                    if source[right] == target[query_right]:
                        continue
                shape = (
                    "prefix"
                    if query_left == 0
                    else "suffix"
                    if query_right == len(target)
                    else "internal"
                )
                span = scope.raw_span_for_token_range(left, right)
                if span[0] < start or span[1] > end:
                    continue
                matches.add(
                    StatementRecoverySpanMatch(
                        span=span,
                        strategy=f"exact_fragment_{shape}_{right - left}",
                        is_prefix_fallback=True,
                        fragment_shape=shape,
                        supported_token_count=right - left,
                        candidate_precision=1.0,
                    )
                )
    return tuple(
        sorted(
            matches,
            key=lambda match: (
                -match.supported_token_count,
                *match.span,
                match.strategy,
            ),
        )
    )


@pytest.mark.parametrize(
    ("source", "query"),
    [
        ("a b c d e f g gap c d e f g h i gap e f g h i j k", "a b c d e f g h i j k"),
        ("a b " * 12, "a b " * 5 + "c"),
        ("a " * 15, "a " * 10),
        ("a b c d e f g h i j k gap a b c d e f g", "a b c d e f g h i j k"),
        ("LEFT, a b c d e f g; RIGHT", "a b c d e f g h"),
    ],
)
def test_maximal_fragments_match_exhaustive_substring_oracle(source, query) -> None:
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="fragment", raw_text=source, document_start=37
    )
    prepared_query = context.prepare_query(query)
    for start, end in ((0, len(source)), (2, len(source) - 2), (4, 16)):
        assert enumerate_exact_fragment_span_matches(
            scope, prepared_query, start_at=start, end_at=end
        ) == _fragment_oracle(scope, prepared_query, start, end)


def _anchor_pair_oracle(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    start: int,
    end: int,
) -> tuple[StatementRecoveryCandidate, ...]:
    source, target = scope.token_values, query.token_values
    first, last = scope.token_range(start, end)
    for width in (8, 6, 4, 3):
        if len(target) < 2 * width + 1:
            continue
        prefixes = _occurrences(source, target[:width], first, last)
        suffixes = _occurrences(source, target[-width:], first, last)
        accepted = []
        for prefix, suffix in product(prefixes, suffixes):
            left, right = prefix[0], suffix[1]
            if suffix[0] < prefix[1] or right - left > 3 * len(target) + 24:
                continue
            evidence = collect_token_evidence(target, source[left:right])
            minimum = max(2 * width, (55 * len(target) + 99) // 100)
            if (
                min(evidence.multiset_overlap_count, evidence.ordered_match_count)
                < minimum
            ):
                continue
            span = scope.raw_span_for_token_range(left, right)
            islands = tuple(
                StatementRecoverySupportedIsland(
                    span=scope.raw_span_for_token_range(*source_span),
                    source_token_span=source_span,
                    query_token_span=(query_left, query_left + width),
                    supported_pairs=tuple(
                        (query_left + offset, source_span[0] + offset)
                        for offset in range(width)
                    ),
                    source_order=order,
                )
                for order, source_span, query_left in (
                    (0, prefix, 0),
                    (1, suffix, len(target) - width),
                )
            )
            accepted.append(
                StatementRecoveryCandidate(
                    span=span,
                    method="aligned_two_sided",
                    start_evidence="prefix_anchor",
                    end_evidence="suffix_anchor",
                    token_evidence=evidence,
                    strategy=f"two_sided_{width}",
                    tier="two_sided",
                    document_start=scope.document_start,
                    supported_token_count=evidence.ordered_match_count,
                    candidate_precision=evidence.candidate_precision,
                    alignment_group=StatementRecoveryAlignmentGroup(
                        identity=(left, right),
                        span=span,
                        source_token_span=(left, right),
                        supported_islands=islands,
                    ),
                )
            )
        if accepted:
            return tuple(accepted)
    return ()


@pytest.mark.parametrize("query_size", [7, 9, 13, 17])
def test_two_sided_candidates_match_cartesian_pair_oracle(query_size) -> None:
    target = [f"word{index}" for index in range(query_size)]
    # Distant anchors, overlapping anchors and several competing suffixes expose
    # range pruning errors; partial raw bounds exercise prepared token bounds.
    source = " ".join(
        [
            *target[-3:],
            *target,
            *target[:8],
            "noise",
            *target[-8:],
            *(["distant"] * (query_size * 3 + 24)),
            *target,
            *target[-8:],
            *target[:8],
        ]
    )
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="anchors", raw_text=source, document_start=113
    )
    query = context.prepare_query(" ".join(target))
    for start, end in ((0, len(source)), (3, len(source) - 3)):
        expected = _anchor_pair_oracle(scope, query, start, end)
        assert expected
        assert (
            enumerate_two_sided_recovery_candidates(
                scope, query, start_at=start, end_at=end, search_context=context
            )
            == expected
        )


def test_long_proof_fragment_fallback_reuses_full_alignment(monkeypatch) -> None:
    target = [
        f"word{index}"
        for index in range(statement_offsets._LONG_PROOF_ENDPOINT_MIN_TOKENS)
    ]
    # Ten supported tokens survive as one fuzzy island, while the distractor
    # prevents either exact run from reaching the six-token fragment threshold.
    source = " ".join([*target[:5], "distractor", *target[5:10]])
    reference = PreparedStatementSearchContext()
    reference_scope = reference.prepare_scope(
        scope_id="long-proof", raw_text=source, document_start=127
    )
    reference_query = reference.prepare_query(" ".join(target))
    expected = statement_offsets.enumerate_statement_recovery_candidates(
        reference_scope,
        reference_query,
        tiers=frozenset({"exact_fragment", "fuzzy_fragment"}),
        search_context=reference,
    )
    assert [candidate.tier for candidate in expected.candidates] == ["fuzzy_fragment"]
    assert expected.candidates[0].supported_token_count == 10

    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="long-proof", raw_text=source, document_start=127
    )
    query = context.prepare_query(" ".join(target))
    full_alignment_calls = []
    group_calls = []
    original_align = statement_offsets.align_token_sequences_semi_global
    original_group = statement_offsets._alignment_group

    def count_alignment(query_values, candidate_values):
        if query_values == query.token_values:
            full_alignment_calls.append(candidate_values)
        return original_align(query_values, candidate_values)

    def count_group(*args, **kwargs):
        group_calls.append(kwargs["window_start"])
        return original_group(*args, **kwargs)

    monkeypatch.setattr(
        statement_offsets, "align_token_sequences_semi_global", count_alignment
    )
    monkeypatch.setattr(statement_offsets, "_alignment_group", count_group)

    actual = statement_offsets.enumerate_proof_recovery_candidates(
        scope, query, search_context=context
    )

    assert actual == expected
    assert full_alignment_calls == [scope.token_values]
    assert group_calls == [0]


def test_alignment_reuses_same_window_across_tiers_and_recomputes_changed_bounds(
    monkeypatch,
) -> None:
    target = [f"word{index}" for index in range(32)]
    source = " ".join([*target[:5], "distractor", *target[5:10]])
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="bounded", raw_text=source, document_start=19
    )
    query = context.prepare_query(" ".join(target))
    shortened_end = source.rindex(" ")
    reference = PreparedStatementSearchContext()
    reference_scope = reference.prepare_scope(
        scope_id="bounded", raw_text=source, document_start=19
    )
    reference_query = reference.prepare_query(" ".join(target))
    expected_shortened = statement_offsets.enumerate_statement_recovery_candidates(
        reference_scope,
        reference_query,
        end_at=shortened_end,
        tiers=frozenset({"fuzzy_fragment"}),
        search_context=reference,
    )
    assert expected_shortened.candidates

    alignment_calls = []
    group_calls = []
    original_align = statement_offsets.align_token_sequences_semi_global
    original_group = statement_offsets._alignment_group

    def count_alignment(query_values, candidate_values):
        alignment_calls.append(candidate_values)
        return original_align(query_values, candidate_values)

    def count_group(*args, **kwargs):
        group_calls.append(kwargs["window_start"])
        return original_group(*args, **kwargs)

    monkeypatch.setattr(
        statement_offsets, "align_token_sequences_semi_global", count_alignment
    )
    monkeypatch.setattr(statement_offsets, "_alignment_group", count_group)

    complete = statement_offsets.enumerate_statement_recovery_candidates(
        scope, query, tiers=frozenset({"semi_global"}), search_context=context
    )
    fragments = statement_offsets.enumerate_statement_recovery_candidates(
        scope, query, tiers=frozenset({"fuzzy_fragment"}), search_context=context
    )
    assert complete.candidates == ()
    assert fragments.candidates
    assert alignment_calls == [scope.token_values]
    assert group_calls == [0]

    shortened = statement_offsets.enumerate_statement_recovery_candidates(
        scope,
        query,
        end_at=shortened_end,
        tiers=frozenset({"fuzzy_fragment"}),
        search_context=context,
    )
    assert shortened == expected_shortened
    assert shortened != fragments
    assert alignment_calls == [scope.token_values, scope.token_values[:-1]]
    assert group_calls == [0, 0]

    repeated = statement_offsets.enumerate_statement_recovery_candidates(
        scope,
        query,
        end_at=shortened_end,
        tiers=frozenset({"fuzzy_fragment"}),
        search_context=context,
    )
    assert repeated == shortened
    assert len(alignment_calls) == len(group_calls) == 2


def test_maximal_fragment_extends_each_supported_diagonal_once():
    from dataclasses import replace

    class CountedTokens(tuple):
        reads = 0

        def __getitem__(self, index):
            self.reads += 1
            return super().__getitem__(index)

    context = PreparedStatementSearchContext()
    words = tuple(f"word{i}" for i in range(160))
    scope = context.prepare_scope(
        scope_id="linear-fragment", raw_text=" ".join(words), document_start=0
    )
    values = CountedTokens(scope.token_values)
    scope = replace(scope, token_values=values)
    query = context.prepare_query(" ".join((*words, "absent")))

    result = enumerate_exact_fragment_span_matches(scope, query)

    assert len(result) == 1
    assert result[0].supported_token_count == len(words)
    assert result[0].span == (0, len(scope.raw_text))
    assert values.reads <= 3 * len(words)
