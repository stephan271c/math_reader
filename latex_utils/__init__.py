"""Shared LaTeX normalization and reference parsing helpers."""

from .aliases import ABSOLUTE_TYPE_GROUP, STATEMENT_ENVIRONMENTS, TYPE_ALIASES
from .normalization import (
    normalize_label_canonical,
    normalize_label_verbatim,
    normalize_reference_label_canonical,
    normalize_reference_label_verbatim,
    normalize_type,
)
from .reference_parsing import (
    find_absolute_references,
    parse_absolute_reference,
    parse_bracket_citation_items,
    parse_equation_labels,
)

__all__ = [
    "ABSOLUTE_TYPE_GROUP",
    "STATEMENT_ENVIRONMENTS",
    "TYPE_ALIASES",
    "find_absolute_references",
    "normalize_label_canonical",
    "normalize_label_verbatim",
    "normalize_reference_label_canonical",
    "normalize_reference_label_verbatim",
    "normalize_type",
    "parse_absolute_reference",
    "parse_bracket_citation_items",
    "parse_equation_labels",
]
