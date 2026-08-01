from __future__ import annotations

from doc_processing.matching.tokens import (
    TokenRange,
    TokenizedText,
    find_token_sequence_matches,
    normalize_tokens_with_spans,
    prefix_suffix_token_variants,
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


def test_token_window_slice_absolute_clamps_to_current_window() -> None:
    tokenized = TokenizedText.from_text("one two three four", str.lower)
    window = tokenized.full_window.slice_absolute(1, 3)

    assert window.token_range == TokenRange(1, 3)
    assert window.absolute_token_range == TokenRange(1, 3)
    assert window.token_count == 2
    assert tokenized.full_window.slice_absolute(-10, 99).token_range == TokenRange(0, 4)
    assert tokenized.full_window.slice_absolute(3, 2).token_range == TokenRange(3, 3)
    assert tokenized.full_window.slice_absolute(99, 100).token_range == TokenRange(4, 4)
    assert tokenized.full_window.slice_absolute(-10, -1).token_range == TokenRange(0, 0)

    nested_window = tokenized.full_window.slice_absolute(1, 4)
    assert nested_window.slice_absolute(0, 2).token_range == TokenRange(1, 2)
    assert nested_window.slice_absolute(3, 99).token_range == TokenRange(3, 4)
    assert nested_window.slice_absolute(0, 99).token_range == TokenRange(1, 4)
    assert nested_window.slice_absolute(0, 1).token_range == TokenRange(1, 1)
    assert nested_window.slice_absolute(4, 3).token_range == TokenRange(4, 4)

    middle_window = tokenized.full_window.slice_absolute(1, 3)
    assert middle_window.slice_absolute(99, 100).token_range == TokenRange(3, 3)
    assert middle_window.slice_absolute(0, -1).token_range == TokenRange(1, 1)


def test_token_window_values_and_search_respect_window_bounds() -> None:
    tokenized = TokenizedText.from_text("zero one two three one two", str.lower)
    window = tokenized.full_window.slice_absolute(1, 4)

    assert list(window.iter_indexed_values()) == [(1, "one"), (2, "two"), (3, "three")]
    assert window.values_for(1, 3) == ("one", "two")
    assert window.values_for(0, 3) is None
    assert window.values_for(1, 5) is None
    assert window.find_sequence_matches(["one", "two"]) == [(1, 3)]
    assert window.find_sequence_matches(["zero", "one"]) == []
    assert window.find_sequence_matches(["one", "two", "three"]) == [(1, 4)]
    assert window.find_sequence_matches(["three", "one"]) == []


def test_token_window_raw_span_for_absolute_strict_requires_in_window_non_empty_range() -> (
    None
):
    tokenized = TokenizedText.from_text("one two three four", str.lower)
    window = tokenized.full_window.slice_absolute(1, 3)

    assert window.raw_span_for() == (4, 13)
    assert window.raw_span_for_absolute_strict(1, 3) == (4, 13)
    assert window.raw_span_for_absolute_strict(0, 3) is None
    assert window.raw_span_for_absolute_strict(1, 99) is None
    assert window.raw_span_for_absolute_strict(1, 1) is None
    assert window.raw_span_for_absolute_strict(2, 1) is None


def test_find_token_sequence_matches_respects_search_bounds() -> None:
    haystack = ["a", "b", "a", "b", "a"]

    assert find_token_sequence_matches(haystack, ["a", "b"]) == [(0, 2), (2, 4)]
    assert find_token_sequence_matches(
        haystack, ["a", "b"], start_token=1, end_token=4
    ) == [(2, 4)]
    assert find_token_sequence_matches(haystack, []) == []
    assert find_token_sequence_matches(haystack, ["b", "b"]) == []
    assert find_token_sequence_matches(haystack, haystack + ["b"]) == []
    assert (
        find_token_sequence_matches(haystack, ["a"], start_token=4, end_token=4) == []
    )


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


def test_prefix_suffix_token_variants_deduplicates_short_sequences() -> None:
    assert prefix_suffix_token_variants(["x", "y", "z"]) == [
        ("full", ["x", "y", "z"], 3)
    ]
