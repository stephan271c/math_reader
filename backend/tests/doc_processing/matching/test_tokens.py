from __future__ import annotations

from typing import get_args

from doc_processing.matching.tokens import (
    TokenVariantMode,
    find_token_sequence_matches,
    normalize_tokens_with_spans,
    prefix_suffix_token_variants,
    raw_span_for_token_range,
    token_values,
)


def test_normalize_tokens_with_spans_preserves_raw_offsets_for_split_tokens() -> None:
    tokens = normalize_tokens_with_spans(
        "Alpha-Beta  gamma",
        lambda value: value.lower().replace("-", " "),
    )

    assert token_values(tokens) == ["alpha", "beta", "gamma"]
    assert [(token.raw_start, token.raw_end) for token in tokens] == [
        (0, 10),
        (0, 10),
        (12, 17),
    ]


def test_raw_span_for_token_range_clamps_to_available_tokens() -> None:
    tokens = normalize_tokens_with_spans("one two three", str.lower)

    assert raw_span_for_token_range(tokens, token_start=-5, token_end=2) == (0, 7)
    assert raw_span_for_token_range(tokens, token_start=1, token_end=99) == (4, 13)
    assert raw_span_for_token_range(tokens, token_start=2, token_end=2) is None


def test_find_token_sequence_matches_respects_search_bounds() -> None:
    haystack = ["a", "b", "a", "b", "a"]

    assert find_token_sequence_matches(haystack, ["a", "b"]) == [(0, 2), (2, 4)]
    assert find_token_sequence_matches(
        haystack, ["a", "b"], start_token=1, end_token=4
    ) == [(2, 4)]
    assert find_token_sequence_matches(haystack, []) == []


def test_prefix_suffix_token_variants_preserves_line_matching_order() -> None:
    variants = prefix_suffix_token_variants("A B C D E F G H I J", normalizer=str.lower)

    assert variants == [
        ("full", ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"], 10),
        ("prefix", ["a", "b", "c", "d", "e", "f", "g", "h"], 8),
        ("suffix", ["c", "d", "e", "f", "g", "h", "i", "j"], 8),
        ("prefix", ["a", "b", "c", "d", "e", "f"], 6),
        ("suffix", ["e", "f", "g", "h", "i", "j"], 6),
        ("prefix", ["a", "b", "c", "d"], 4),
        ("suffix", ["g", "h", "i", "j"], 4),
        ("prefix", ["a", "b", "c"], 3),
        ("suffix", ["h", "i", "j"], 3),
    ]
    assert {mode for mode, _tokens, _count in variants} == {
        "full",
        "prefix",
        "suffix",
    }
    assert set(get_args(TokenVariantMode)) == {"full", "prefix", "suffix"}


def test_prefix_suffix_token_variants_deduplicates_short_sequences() -> None:
    assert prefix_suffix_token_variants(["x", "y", "z"]) == [
        ("full", ["x", "y", "z"], 3)
    ]
