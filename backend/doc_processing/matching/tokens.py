from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

TokenVariantMode = Literal["full", "prefix", "suffix"]


@dataclass(frozen=True, slots=True)
class NormalizedToken:
    value: str
    raw_start: int
    raw_end: int


def normalize_tokens_with_spans(
    text: str,
    normalizer: Callable[[str], str],
) -> list[NormalizedToken]:
    tokens: list[NormalizedToken] = []
    for match in re.finditer(r"\S+", text):
        raw = match.group(0)
        normalized = normalizer(raw)
        if not normalized:
            continue
        for part in normalized.split():
            if part:
                tokens.append(
                    NormalizedToken(
                        value=part,
                        raw_start=match.start(),
                        raw_end=match.end(),
                    )
                )
    return tokens


def token_values(tokens: Sequence[NormalizedToken]) -> list[str]:
    return [token.value for token in tokens]


def raw_span_for_token_range(
    tokens: Sequence[NormalizedToken],
    *,
    token_start: int,
    token_end: int,
) -> tuple[int, int] | None:
    if not tokens or token_start >= token_end:
        return None
    token_start = max(0, min(token_start, len(tokens) - 1))
    token_end = max(token_start + 1, min(token_end, len(tokens)))
    return tokens[token_start].raw_start, tokens[token_end - 1].raw_end


def find_token_sequence_matches(
    haystack: Sequence[str],
    needle: Sequence[str],
    *,
    start_token: int = 0,
    end_token: int | None = None,
) -> list[tuple[int, int]]:
    if not needle:
        return []
    if end_token is None:
        end_token = len(haystack)
    start_token = max(0, min(start_token, len(haystack)))
    end_token = max(start_token, min(end_token, len(haystack)))
    needle_values = tuple(needle)
    needle_len = len(needle_values)
    max_start = end_token - needle_len
    if max_start < start_token:
        return []

    matches: list[tuple[int, int]] = []
    for index in range(start_token, max_start + 1):
        if tuple(haystack[index : index + needle_len]) == needle_values:
            matches.append((index, index + needle_len))
    return matches


def prefix_suffix_token_variants(
    value: str | Sequence[str],
    *,
    normalizer: Callable[[str], str] | None = None,
    counts: Sequence[int] = (8, 6, 4, 3),
) -> list[tuple[TokenVariantMode, list[str], int]]:
    if isinstance(value, str):
        full_tokens = (normalizer(value) if normalizer is not None else value).split()
    else:
        full_tokens = list(value)
    if not full_tokens:
        return []

    variants: list[tuple[TokenVariantMode, list[str], int]] = [
        ("full", full_tokens, len(full_tokens))
    ]
    unique: set[tuple[str, ...]] = {tuple(full_tokens)}
    if len(full_tokens) < 4:
        return variants

    for count in counts:
        if len(full_tokens) <= count:
            continue
        prefix = tuple(full_tokens[:count])
        if prefix not in unique:
            unique.add(prefix)
            variants.append(("prefix", list(prefix), count))
        suffix = tuple(full_tokens[-count:])
        if suffix not in unique:
            unique.add(suffix)
            variants.append(("suffix", list(suffix), count))
    return variants
