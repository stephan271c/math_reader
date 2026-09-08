"""Token windows with raw-text span provenance for matching algorithms."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

TokenVariantMode = Literal["full", "prefix", "suffix"]


@dataclass(frozen=True, slots=True)
class NormalizedToken:
    """Normalized token value plus its half-open span in the original string."""

    value: str
    raw_start: int
    raw_end: int


@dataclass(frozen=True, slots=True)
class TokenRange:
    """Half-open absolute token range: ``start`` is included, ``end`` is excluded."""

    start: int
    end: int

    @property
    def is_empty(self) -> bool:
        return self.start >= self.end

    def clamped(self, token_count: int) -> TokenRange:
        start = max(0, min(self.start, token_count))
        end = max(start, min(self.end, token_count))
        return TokenRange(start, end)


@dataclass(frozen=True, slots=True)
class TokenizedText:
    """Text normalized into tokens while preserving raw character offsets."""

    text: str
    tokens: tuple[NormalizedToken, ...]
    values: tuple[str, ...]

    @classmethod
    def from_text(
        cls,
        text: str,
        normalizer: Callable[[str], str],
    ) -> TokenizedText:
        tokens = tuple(normalize_tokens_with_spans(text, normalizer))
        return cls(
            text=text,
            tokens=tokens,
            values=tuple(token_values(tokens)),
        )

    @property
    def full_window(self) -> TokenWindow:
        return TokenWindow(
            source=self,
            token_range=TokenRange(0, len(self.tokens)),
        )


@dataclass(frozen=True, slots=True)
class TokenWindow:
    """A clamped view over absolute token indexes from one tokenized source."""

    source: TokenizedText
    token_range: TokenRange

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "token_range",
            self.token_range.clamped(len(self.source.tokens)),
        )

    @property
    def start_token(self) -> int:
        return self.token_range.start

    @property
    def end_token(self) -> int:
        return self.token_range.end

    @property
    def has_tokens(self) -> bool:
        return not self.token_range.is_empty

    @property
    def token_count(self) -> int:
        return self.end_token - self.start_token

    @property
    def absolute_token_range(self) -> TokenRange:
        return self.token_range

    def slice_absolute(self, token_start: int, token_end: int) -> TokenWindow:
        start = max(self.start_token, min(token_start, self.end_token))
        end = max(start, min(self.end_token, token_end))
        return TokenWindow(
            source=self.source,
            token_range=TokenRange(start, end),
        )

    def iter_indexed_values(self) -> Iterator[tuple[int, str]]:
        for token_index in range(self.start_token, self.end_token):
            yield token_index, self.source.values[token_index]

    def values_for(self, token_start: int, token_end: int) -> tuple[str, ...] | None:
        if (
            token_start < self.start_token
            or token_end > self.end_token
            or token_start > token_end
        ):
            return None
        return self.source.values[token_start:token_end]

    def find_sequence_matches(
        self,
        needle: Sequence[str],
    ) -> list[tuple[int, int]]:
        return find_token_sequence_matches(
            self.source.values,
            needle,
            start_token=self.start_token,
            end_token=self.end_token,
        )

    def raw_span_for(self) -> tuple[int, int] | None:
        return self.raw_span_for_absolute_strict(self.start_token, self.end_token)

    def raw_span_for_absolute_strict(
        self,
        token_start: int,
        token_end: int,
    ) -> tuple[int, int] | None:
        if (
            token_start < self.start_token
            or token_end > self.end_token
            or token_start >= token_end
        ):
            return None
        return _raw_span_for_clamped_token_bounds(
            self.source.tokens,
            token_start=token_start,
            token_end=token_end,
        )


def normalize_tokens_with_spans(
    text: str,
    normalizer: Callable[[str], str],
) -> list[NormalizedToken]:
    """Normalize independent non-whitespace runs with raw half-open spans.

    This legacy helper intentionally does not claim whole-input transforms such
    as cross-line dehyphenation.  Profiles that own those transforms must scan
    the full input, as ``RenderedAlignmentTokens`` and ``StatementOffsetTokens``
    do.
    """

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


def _raw_span_for_clamped_token_bounds(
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
    """Return exact token-sequence matches as half-open absolute token ranges."""

    if not needle:
        return []
    if end_token is None:
        end_token = len(haystack)
    start_token = max(0, min(start_token, len(haystack)))
    end_token = max(start_token, min(end_token, len(haystack)))
    needle_len = len(needle)
    max_start = end_token - needle_len
    if max_start < start_token:
        return []

    # KMP avoids query-sized copies at every source position and retains
    # overlapping matches by falling back to the longest supported prefix.
    needle_values = tuple(needle)
    prefix_lengths = [0] * needle_len
    supported = 0
    for index in range(1, needle_len):
        while supported and needle_values[index] != needle_values[supported]:
            supported = prefix_lengths[supported - 1]
        if needle_values[index] == needle_values[supported]:
            supported += 1
        prefix_lengths[index] = supported

    matches: list[tuple[int, int]] = []
    supported = 0
    for index in range(start_token, end_token):
        value = haystack[index]
        while supported and value != needle_values[supported]:
            supported = prefix_lengths[supported - 1]
        if value == needle_values[supported]:
            supported += 1
        if supported == needle_len:
            matches.append((index + 1 - needle_len, index + 1))
            supported = prefix_lengths[supported - 1]
    return matches


def prefix_suffix_token_variants(
    value: str | Sequence[str],
    *,
    normalizer: Callable[[str], str] | None = None,
    counts: Sequence[int] = (8, 6, 4, 3),
) -> list[tuple[TokenVariantMode, list[str], int]]:
    """Build conservative edge-token fallbacks for truncated line matching."""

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
