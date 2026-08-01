"""Statement-name normalization used by registry resolution."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
import re
from typing import Literal, TypeAlias

from doc_processing.latex_utils.references.normalization import (
    VisibleLocatorKind,
    VisibleLocatorVariant,
    VisibleStatementNameKey,
    normalize_label_canonical,
)
from doc_processing.latex_utils.statements.types import (
    STATEMENT_ENVIRONMENTS,
    STATEMENT_TYPE_EDIT_DISTANCE,
    TYPE_ALIASES,
)

StatementTypeMatchMethod = Literal[
    "exact",
    "exact_alias",
    "exact_plural",
    "type_typo",
]
StatementLabelNormalizationTier: TypeAlias = VisibleLocatorKind


@dataclass(frozen=True, slots=True)
class StatementTypeMatch:
    """Categorical evidence for one recognized statement-type surface."""

    canonical_type: str
    method: StatementTypeMatchMethod
    matched_alias: str | None = None
    edit_distance: int | None = None


__all__ = [
    "StatementTypeMatch",
    "StatementTypeMatchMethod",
    "StatementLabelNormalizationTier",
    "is_plausible_statement_type_surface",
    "match_statement_type",
    "normalize_statement_label_variants",
    "statement_type_edit_distance",
]


def normalize_statement_label_variants(
    raw_label: str,
    *,
    parent_label: str | None = None,
) -> tuple[VisibleLocatorVariant, ...]:
    """Return ordered, named locator tiers without editing structured content."""

    variants = [
        item
        for item in VisibleStatementNameKey.from_parts(None, raw_label).locators
        if item.kind != "parent_subitem"
    ]
    if parent_label is not None:
        normalized_parent = normalize_label_canonical(parent_label)
        if normalized_parent and all(
            item.value != normalized_parent for item in variants
        ):
            variants.append(VisibleLocatorVariant("parent_subitem", normalized_parent))
    return tuple(variants)


def _compact_type(raw_type: str) -> str:
    return re.sub(r"[^a-z]", "", raw_type.lower())


def _plural_canonical(compact: str) -> str | None:
    if compact.endswith("ies"):
        singular_y = compact[:-3] + "y"
        if singular_y in TYPE_ALIASES:
            return TYPE_ALIASES[singular_y]
    if compact.endswith("s") and compact[:-1] in TYPE_ALIASES:
        return TYPE_ALIASES[compact[:-1]]
    return None


def match_statement_type(
    raw_type: str,
    *,
    eligible_canonical_types: Collection[str] | None = None,
) -> StatementTypeMatch | None:
    """Resolve a type surface, fuzzing only full canonical type names.

    When registry candidates are supplied, typo repair is conditioned on their
    canonical types. Equal nearest canonical types abstain rather than relying on
    vocabulary or registry iteration order.
    """

    compact = _compact_type(raw_type)
    if not compact:
        return None

    eligible = (
        set(eligible_canonical_types)
        if eligible_canonical_types is not None
        else set(STATEMENT_ENVIRONMENTS)
    )
    if compact in eligible:
        return StatementTypeMatch(canonical_type=compact, method="exact")

    canonical = TYPE_ALIASES.get(compact)
    if canonical in eligible:
        return StatementTypeMatch(
            canonical_type=canonical,
            method="exact_alias",
            matched_alias=compact,
        )

    plural_canonical = _plural_canonical(compact)
    if plural_canonical in eligible:
        return StatementTypeMatch(
            canonical_type=plural_canonical,
            method="exact_plural",
            matched_alias=compact,
        )

    nearest: list[tuple[int, str]] = []
    for candidate in sorted(eligible):
        if candidate not in STATEMENT_ENVIRONMENTS:
            continue
        distance = statement_type_edit_distance(compact, candidate)
        max_distance = _type_edit_budget(candidate)
        if distance <= max_distance:
            nearest.append((distance, candidate))
    if not nearest:
        return None

    best_distance = min(item[0] for item in nearest)
    best_types = [
        canonical for distance, canonical in nearest if distance == best_distance
    ]
    if len(best_types) != 1:
        return None
    return StatementTypeMatch(
        canonical_type=best_types[0],
        method="type_typo",
        edit_distance=best_distance,
    )


def is_plausible_statement_type_surface(raw_type: str) -> bool:
    """Guard automatic prose parsing from treating ordinary verbs as types."""

    compact = _compact_type(raw_type)
    if compact == "statement" or compact in TYPE_ALIASES or _plural_canonical(compact):
        return True
    if len(compact) >= 3 and any(
        statement_type_edit_distance(compact, alias) <= 1 for alias in TYPE_ALIASES
    ):
        return True
    return any(
        statement_type_edit_distance(compact, canonical)
        <= _type_edit_budget(canonical) + 1
        for canonical in STATEMENT_ENVIRONMENTS
    )


def _type_edit_budget(canonical: str) -> int:
    short_length = int(STATEMENT_TYPE_EDIT_DISTANCE["short_canonical_max_length"])
    if len(canonical) <= short_length:
        return int(STATEMENT_TYPE_EDIT_DISTANCE["short_canonical_max_distance"])
    return int(STATEMENT_TYPE_EDIT_DISTANCE["long_canonical_max_distance"])


def statement_type_edit_distance(left: str, right: str) -> int:
    """Return ordinary Levenshtein distance; transpositions are two edits."""

    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            cost = 0 if left_char == right_char else 1
            current.append(
                min(
                    previous[right_index] + 1,
                    current[right_index - 1] + 1,
                    previous[right_index - 1] + cost,
                )
            )
        previous = current
    return previous[-1]
