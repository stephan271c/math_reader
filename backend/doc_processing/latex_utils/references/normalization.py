"""Label and type normalization contracts for LaTeX references.

Authoritative TeX/AUX labels preserve their argument content exactly. Prose
locator helpers separately lowercase, strip delimiters and whitespace, and may
drop trailing sub-items for cross-reference matching. Verbatim prose labels
keep case for callers that need display fidelity.
"""

from __future__ import annotations

import re
from typing import Any, NewType

from ..statements.types import TYPE_ALIASES

SUBITEM_TRAILING_RE = re.compile(
    r"(?:\.\(\s*[a-zivxlcdm]+\s*\)|\(\s*[a-zivxlcdm]+\s*\))$",
    re.IGNORECASE,
)

SourceLabelKey = NewType("SourceLabelKey", str)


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
