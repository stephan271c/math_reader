"""Label and type normalization contracts for LaTeX references.

Authoritative TeX/AUX labels preserve their argument content exactly. Prose
locator helpers separately lowercase, strip delimiters and whitespace, and may
drop trailing sub-items for cross-reference matching. Verbatim prose labels
keep case for callers that need display fidelity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, NewType, TypeAlias

from ..statements.types import TYPE_ALIASES

SUBITEM_TRAILING_RE = re.compile(
    r"(?:\.\(\s*[a-zivxlcdm]+\s*\)|\(\s*[a-zivxlcdm]+\s*\))$",
    re.IGNORECASE,
)

SourceLabelKey = NewType("SourceLabelKey", str)
VisibleLocatorKind: TypeAlias = Literal[
    "exact",
    "terminal_punctuation",
    "parent_subitem",
]

VISIBLE_STATEMENT_NAME_PROFILE_ID = "visible-statement-name-v1"
SOURCE_LABEL_PROFILE_ID = "source-label-v1"
SOURCE_STATEMENT_TYPE_PROFILE_ID = "source-statement-type-v1"


@dataclass(frozen=True, slots=True)
class VisibleLocatorVariant:
    """One explicit visible-locator normalization tier."""

    kind: VisibleLocatorKind
    value: str


@dataclass(frozen=True, slots=True)
class VisibleStatementNameKey:
    """Structured prose name without conflating exact and relaxed locators."""

    canonical_type: str | None
    locators: tuple[VisibleLocatorVariant, ...]
    profile_id: str = VISIBLE_STATEMENT_NAME_PROFILE_ID

    @property
    def exact_locator(self) -> str | None:
        return self.locators[0].value if self.locators else None

    @classmethod
    def from_parts(cls, raw_type: Any, raw_locator: Any) -> "VisibleStatementNameKey":
        exact = normalize_label_canonical(raw_locator)
        if exact is None:
            return cls(canonical_type=normalize_type(raw_type), locators=())

        variants = [VisibleLocatorVariant("exact", exact)]
        terminal = exact.rstrip(".")
        if terminal and terminal != exact:
            variants.append(VisibleLocatorVariant("terminal_punctuation", terminal))
        parent = normalize_reference_label_canonical(exact)
        if parent and all(item.value != parent for item in variants):
            variants.append(VisibleLocatorVariant("parent_subitem", parent))
        return cls(
            canonical_type=normalize_type(raw_type),
            locators=tuple(variants),
        )


def normalize_type(raw_type: Any) -> str | None:
    """Map a textual statement type or alias to its canonical type name."""
    if not isinstance(raw_type, str):
        return None
    compact = re.sub(r"[^a-z]", "", raw_type.lower())
    if not compact:
        return None
    if compact in TYPE_ALIASES:
        return TYPE_ALIASES[compact]
    if compact.endswith("ies"):
        singular_y = compact[:-3] + "y"
        if singular_y in TYPE_ALIASES:
            return TYPE_ALIASES[singular_y]
    if compact.endswith("s") and compact[:-1] in TYPE_ALIASES:
        return TYPE_ALIASES[compact[:-1]]
    return None


def normalize_source_statement_type(raw_type: Any) -> str | None:
    """Normalize a source-facing statement type without semantic aliasing.

    This key is deliberately distinct from :func:`normalize_type`: two custom
    theorem titles may both map to canonical ``other`` while remaining
    different typed-prose lookup namespaces.
    """

    if not isinstance(raw_type, str):
        return None
    compact = re.sub(r"[^a-z0-9]", "", raw_type.casefold())
    return compact or None


def _strip_balanced_outer_delimiters(text: str) -> str:
    pairs = {"(": ")", "[": "]", "{": "}"}
    current = text
    while len(current) >= 2:
        left = current[0]
        right = current[-1]
        expected = pairs.get(left)
        if expected is None or right != expected:
            break
        current = current[1:-1].strip()
    return current


def _normalize_label(raw_label: Any, *, lowercase: bool) -> str | None:
    if raw_label is None:
        return None
    text = str(raw_label).strip()
    if not text:
        return None
    text = _strip_balanced_outer_delimiters(text)
    text = re.sub(r"\s+", "", text)
    if not text:
        return None
    return text.lower() if lowercase else text


def normalize_label_canonical(raw_label: Any) -> str | None:
    """Normalize a raw label key without applying reference-specific trimming."""
    return _normalize_label(raw_label, lowercase=True)


def normalize_source_label_key(raw_label: Any) -> SourceLabelKey | None:
    """Validate an authoritative TeX/AUX key without changing its content.

    Whitespace inside a captured command argument is key content in TeX and is
    therefore preserved along with case, punctuation, delimiters, and subitems.
    """

    if not isinstance(raw_label, str) or raw_label == "":
        return None
    return SourceLabelKey(raw_label)


def normalize_label_verbatim(raw_label: Any) -> str | None:
    """Normalize a raw label key while preserving case."""
    return _normalize_label(raw_label, lowercase=False)


def _normalize_reference_label(raw_label: Any, *, lowercase: bool) -> str | None:
    normalized = _normalize_label(raw_label, lowercase=lowercase)
    if not normalized:
        return None

    current = normalized
    while True:
        candidate = SUBITEM_TRAILING_RE.sub("", current).rstrip(".")
        if candidate == current:
            break
        current = candidate

    return current or None


def normalize_reference_label_canonical(raw_label: Any) -> str | None:
    """Normalize a label for semantic reference matching."""
    return _normalize_reference_label(raw_label, lowercase=True)


def normalize_reference_label_verbatim(raw_label: Any) -> str | None:
    """Normalize a reference label while preserving case."""
    return _normalize_reference_label(raw_label, lowercase=False)
