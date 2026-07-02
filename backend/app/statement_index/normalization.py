"""Statement-name normalization used by lookup and mention resolution."""

from __future__ import annotations

import re

from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.latex_utils.statements.types import TYPE_ALIASES

__all__ = [
    "normalize_statement_label_candidates",
    "normalize_statement_type_with_typos",
]


def normalize_statement_label_candidates(raw_label: str) -> tuple[str, ...]:
    """Return canonical label candidates without broad fuzzy matching."""

    normalized_label = normalize_label_canonical(raw_label)
    if not normalized_label:
        return ()
    candidates = [normalized_label]
    stripped_label = normalized_label.rstrip(".")
    if stripped_label and stripped_label != normalized_label:
        candidates.append(stripped_label)
    return tuple(candidates)


def normalize_statement_type_with_typos(raw_type: str) -> str | None:
    """Normalize a statement type, allowing small prose/OCR typos only."""

    normalized_type = normalize_type(raw_type)
    if normalized_type is not None:
        return normalized_type

    normalized_candidate = " ".join(raw_type.lower().split())
    if not normalized_candidate:
        return None
    for alias in TYPE_ALIASES:
        if _statement_type_matches(normalized_candidate, alias):
            return normalize_type(alias)
    return None


def _statement_type_matches(candidate: str, expected: str) -> bool:
    if not candidate or candidate[0] != expected[0]:
        return False
    compact_candidate = re.sub(r"\s+", "", candidate)
    compact_expected = re.sub(r"\s+", "", expected)
    max_distance = 1 if len(compact_expected) <= 7 else 2
    return _edit_distance_at_most(compact_candidate, compact_expected, max_distance)


def _edit_distance_at_most(left: str, right: str, max_distance: int) -> bool:
    if abs(len(left) - len(right)) > max_distance:
        return False
    if left == right:
        return True

    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        row_minimum = current[0]
        for right_index, right_char in enumerate(right, start=1):
            cost = 0 if left_char == right_char else 1
            value = min(
                previous[right_index] + 1,
                current[right_index - 1] + 1,
                previous[right_index - 1] + cost,
            )
            current.append(value)
            row_minimum = min(row_minimum, value)
        if row_minimum > max_distance:
            return False
        previous = current
    return previous[len(right)] <= max_distance
