"""Recover markdown spans for extracted statement text.

Returned spans are zero-based, half-open character offsets into the supplied
markdown text. Prefix fallbacks are intentionally marked because they are useful
for recovery but are not canonical statement boundaries on their own.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from doc_processing.matching.normalization import StatementOffsetTokens
from doc_processing.matching.tokens import find_token_sequence_matches


@dataclass(frozen=True, slots=True)
class StatementRecoverySpanMatch:
    """A candidate markdown span and whether it came from lossy prefix recovery."""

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


def _direct_matches(
    markdown_text: str,
    needle_text: str,
    *,
    start_at: int,
    end_at: int,
    case_sensitive: bool,
) -> list[tuple[int, int]]:
    needle = needle_text if case_sensitive else needle_text.lower()
    haystack = markdown_text if case_sensitive else markdown_text.lower()
    matches: list[tuple[int, int]] = []
    cursor = start_at
    while cursor < end_at:
        found = haystack.find(needle, cursor, end_at)
        if found < 0:
            break
        end = found + len(needle_text)
        if _has_token_boundaries(markdown_text, found, end):
            matches.append((found, end))
        cursor = found + 1
    return matches


def _whitespace_matches(
    markdown_text: str,
    needle_text: str,
    *,
    start_at: int,
    end_at: int,
) -> list[tuple[int, int]]:
    tokens = [re.escape(token) for token in needle_text.split() if token]
    if not tokens:
        return []
    pattern = r"\s+".join(tokens)
    window = markdown_text[start_at:end_at]
    matches: list[tuple[int, int]] = []
    for match in re.finditer(pattern, window, flags=re.IGNORECASE):
        start = start_at + match.start()
        end = start_at + match.end()
        if _has_token_boundaries(markdown_text, start, end):
            matches.append((start, end))
    return matches


@dataclass(frozen=True, slots=True)
class _StatementRecoveryCandidate:
    text: str
    strategy: str
    is_prefix_fallback: bool


def _compact_text(text: str) -> str:
    return " ".join(text.split())


def _statement_recovery_candidates(text: str) -> list[_StatementRecoveryCandidate]:
    compact = _compact_text(text)
    if not compact:
        return []

    candidates: list[_StatementRecoveryCandidate] = []
    # Long LLM statement strings often include proof-adjacent prose. Prefix
    # candidates let enrichment find an anchor without pretending it is final.
    words = compact.split()
    for count in (24, 16, 12, 8):
        if len(words) > count:
            candidates.append(
                _StatementRecoveryCandidate(
                    text=" ".join(words[:count]),
                    strategy=f"word_prefix_{count}",
                    is_prefix_fallback=True,
                )
            )
    offset_tokens = StatementOffsetTokens.from_text(compact).tokens
    for length in (240, 180, 120, 80, 60):
        eligible = [token for token in offset_tokens if token.raw_end <= length]
        if len(compact) > length and eligible:
            whole_token_end = eligible[-1].raw_end
            candidates.append(
                _StatementRecoveryCandidate(
                    text=compact[:whole_token_end].rstrip(" ,;:."),
                    strategy=f"char_prefix_{length}",
                    is_prefix_fallback=True,
                )
            )

    unique: list[_StatementRecoveryCandidate] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate.text and candidate.text not in seen:
            seen.add(candidate.text)
            unique.append(candidate)
    return unique


def enumerate_statement_recovery_span_matches(
    markdown_text: str,
    text: str,
    *,
    start_at: int = 0,
    end_at: int | None = None,
) -> tuple[StatementRecoverySpanMatch, ...]:
    """Enumerate whole-token full and prefix anchors in a bounded source scope."""
    if not text.strip():
        return ()
    clamped_start = max(0, min(start_at, len(markdown_text)))
    clamped_end = (
        len(markdown_text)
        if end_at is None
        else max(0, min(end_at, len(markdown_text)))
    )
    if clamped_start >= clamped_end:
        return ()

    matches: dict[tuple[int, int], StatementRecoverySpanMatch] = {}

    def add(span: tuple[int, int], strategy: str, *, prefix: bool) -> None:
        current = matches.get(span)
        candidate = StatementRecoverySpanMatch(span, strategy, prefix)
        if current is None or _strategy_rank(strategy) > _strategy_rank(
            current.strategy
        ):
            matches[span] = candidate

    for span in _direct_matches(
        markdown_text,
        text,
        start_at=clamped_start,
        end_at=clamped_end,
        case_sensitive=True,
    ):
        add(span, "direct", prefix=False)
    for span in _direct_matches(
        markdown_text,
        text,
        start_at=clamped_start,
        end_at=clamped_end,
        case_sensitive=False,
    ):
        add(span, "case_insensitive_direct", prefix=False)
    for span in _whitespace_matches(
        markdown_text,
        text,
        start_at=clamped_start,
        end_at=clamped_end,
    ):
        add(span, "compact_whitespace", prefix=False)

    source_profile = StatementOffsetTokens.from_text(markdown_text)
    statement_profile = StatementOffsetTokens.from_text(text)
    scoped_tokens = [
        (index, token)
        for index, token in enumerate(source_profile.tokens)
        if token.raw_start >= clamped_start and token.raw_end <= clamped_end
    ]
    if scoped_tokens and statement_profile.values:
        first_index = scoped_tokens[0][0]
        last_index = scoped_tokens[-1][0] + 1
        for token_start, token_end in find_token_sequence_matches(
            source_profile.values,
            statement_profile.values,
            start_token=first_index,
            end_token=last_index,
        ):
            add(
                (
                    source_profile.tokens[token_start].raw_start,
                    source_profile.tokens[token_end - 1].raw_end,
                ),
                "normalized_full",
                prefix=False,
            )

    for recovery in _statement_recovery_candidates(text):
        for span in _whitespace_matches(
            markdown_text,
            recovery.text,
            start_at=clamped_start,
            end_at=clamped_end,
        ):
            add(span, recovery.strategy, prefix=True)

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


def find_statement_recovery_span_match(
    markdown_text: str,
    text: str,
    *,
    start_at: int = 0,
) -> StatementRecoverySpanMatch | None:
    matches = enumerate_statement_recovery_span_matches(
        markdown_text,
        text,
        start_at=start_at,
    )
    return matches[0] if matches else None
