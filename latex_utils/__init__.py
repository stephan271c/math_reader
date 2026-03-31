"""Shared LaTeX normalization and reference parsing helpers."""

from .aliases import ABSOLUTE_TYPE_GROUP, STATEMENT_ENVIRONMENTS, TYPE_ALIASES
from .citation_parsing import (
    extract_citation_items,
    extract_citation_token,
    extract_locator_from_citation_group,
    parse_assumption_labels,
    parse_citation_command_items,
    parse_citation_groups,
    parse_pure_citation,
    should_skip_semantic_citation_parse,
)
from .normalization import (
    normalize_label_canonical,
    normalize_label_verbatim,
    normalize_reference_label_canonical,
    normalize_reference_label_verbatim,
    normalize_type,
)
from .text_normalization import (
    LATEX_COMMAND_TOKEN_MAP,
    join_spaced_letters,
    normalize_latex_text,
    normalize_operators,
    replace_latex_command,
    strip_citations_and_refs,
    strip_latex_comments,
    strip_latex_delimiters,
    strip_remaining_latex,
    unwrap_format_commands,
)
from .reference_parsing import (
    find_absolute_references,
    parse_absolute_reference,
    parse_bracket_citation_items,
    parse_equation_labels,
    parse_sub_locator,
)

__all__ = [
    "ABSOLUTE_TYPE_GROUP",
    "STATEMENT_ENVIRONMENTS",
    "TYPE_ALIASES",
    "extract_citation_items",
    "extract_citation_token",
    "extract_locator_from_citation_group",
    "find_absolute_references",
    "normalize_label_canonical",
    "normalize_label_verbatim",
    "normalize_latex_text",
    "normalize_operators",
    "normalize_reference_label_canonical",
    "normalize_reference_label_verbatim",
    "normalize_type",
    "parse_absolute_reference",
    "parse_assumption_labels",
    "parse_citation_command_items",
    "parse_citation_groups",
    "parse_bracket_citation_items",
    "parse_equation_labels",
    "parse_pure_citation",
    "parse_sub_locator",
    "LATEX_COMMAND_TOKEN_MAP",
    "join_spaced_letters",
    "replace_latex_command",
    "strip_citations_and_refs",
    "strip_latex_comments",
    "strip_latex_delimiters",
    "strip_remaining_latex",
    "should_skip_semantic_citation_parse",
    "unwrap_format_commands",
]
