"""Classify LaTeX labels that should not resolve as math statements.

Context markers win over prefixes because labels such as ``fig:main`` can be
ambiguous outside their surrounding figure, table, section, or list source.
"""

from __future__ import annotations

import re
from typing import Literal

from .normalization import normalize_reference_label_canonical, normalize_type

FIGURE_CONTEXT_RE = re.compile(
    r"\\begin\{figure\*?\}|\\caption\{|\\includegraphics", re.IGNORECASE
)
TABLE_CONTEXT_RE = re.compile(r"\\begin\{table\*?\}", re.IGNORECASE)
SECTION_CONTEXT_RE = re.compile(
    r"\\(?:sub)*section\*?\{|\\chapter\*?\{|\\part\*?\{|\\paragraph\*?\{", re.IGNORECASE
)
ITEM_CONTEXT_RE = re.compile(
    r"\\item\b|\\begin\{(?:itemize|enumerate|description)\}", re.IGNORECASE
)

NonMathLabelKind = Literal["figure", "table", "section", "item"]

NON_MATH_LABEL_PREFIXES: dict[NonMathLabelKind, tuple[str, ...]] = {
    "figure": ("fig", "figure", "img", "image", "plot"),
    "table": ("tab", "table", "tbl"),
    "section": (
        "sec",
        "section",
        "subsec",
        "subsection",
        "chap",
        "chapter",
        "app",
        "appendix",
    ),
    "item": ("item", "itm", "enum"),
}

NON_MATH_REASON_PRIORITY = {
    "figure": 0,
    "table": 1,
    "section": 2,
    "item": 3,
}

TYPE_LABEL_PREFIX_RE = re.compile(r"^(?P<prefix>[A-Za-z]+)[:._-]+(?P<suffix>.+)$")


def _has_prefix_boundary(label: str, prefix: str) -> bool:
    if label == prefix:
        return True
    if not label.startswith(prefix):
        return False
    next_idx = len(prefix)
    if next_idx >= len(label):
        return True
    return label[next_idx] in {":", ".", "_", "-"} or label[next_idx].isdigit()


def infer_non_math_label_reason(label: str, context: str) -> NonMathLabelKind | None:
    """Return the non-math scope reason for a label, if one is evident."""
    normalized_label = normalize_reference_label_canonical(label)
    if not normalized_label:
        return None

    if FIGURE_CONTEXT_RE.search(context):
        return "figure"
    if TABLE_CONTEXT_RE.search(context):
        return "table"
    if SECTION_CONTEXT_RE.search(context):
        return "section"
    if ITEM_CONTEXT_RE.search(context):
        return "item"

    for reason, prefixes in NON_MATH_LABEL_PREFIXES.items():
        if any(_has_prefix_boundary(normalized_label, prefix) for prefix in prefixes):
            return reason
    return None


def parse_typed_label_suffix(label_key: str) -> tuple[str, str] | None:
    """Parse labels like ``thm:2.1`` into canonical type and numeric suffix."""
    match = TYPE_LABEL_PREFIX_RE.match(label_key)
    if not match:
        return None

    prefix = normalize_type(match.group("prefix"))
    suffix = normalize_reference_label_canonical(match.group("suffix"))
    if not prefix or not suffix:
        return None
    if not any(ch.isdigit() for ch in suffix):
        return None
    return prefix, suffix


__all__ = [
    "FIGURE_CONTEXT_RE",
    "ITEM_CONTEXT_RE",
    "NON_MATH_LABEL_PREFIXES",
    "NON_MATH_REASON_PRIORITY",
    "NonMathLabelKind",
    "SECTION_CONTEXT_RE",
    "TABLE_CONTEXT_RE",
    "TYPE_LABEL_PREFIX_RE",
    "infer_non_math_label_reason",
    "parse_typed_label_suffix",
]
