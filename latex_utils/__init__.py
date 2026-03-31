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
from .bibliography import extract_bibliography_registry
from .environment_discovery import discover_statement_environments
from .normalization import (
    normalize_label_canonical,
    normalize_label_verbatim,
    normalize_reference_label_canonical,
    normalize_reference_label_verbatim,
    normalize_type,
)
from .patterns import BIBITEM_RE, CITE_COMMAND_RE, LABEL_RE, REF_COMMAND_RE
from .reference_mentions import TEXTUAL_LABEL_TOKEN, extract_references_from_text
from .reference_policy import ReferencePolicy, build_reference_policy
from .text_normalization import (
    LATEX_COMMAND_TOKEN_MAP,
    has_unescaped_comment,
    is_position_commented,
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
from .statement_text import (
    extract_trailing_proof,
    extract_trailing_proof_with_offset,
    find_first_proof_marker,
    normalize_shorthand_env_endings,
    split_statement_and_proof,
    split_statement_and_proof_with_offset,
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
    "BIBITEM_RE",
    "CITE_COMMAND_RE",
    "ReferencePolicy",
    "STATEMENT_ENVIRONMENTS",
    "TEXTUAL_LABEL_TOKEN",
    "TYPE_ALIASES",
    "build_reference_policy",
    "discover_statement_environments",
    "extract_bibliography_registry",
    "extract_citation_items",
    "extract_citation_token",
    "extract_locator_from_citation_group",
    "extract_references_from_text",
    "extract_trailing_proof",
    "extract_trailing_proof_with_offset",
    "find_absolute_references",
    "find_first_proof_marker",
    "LABEL_RE",
    "normalize_label_canonical",
    "normalize_label_verbatim",
    "normalize_latex_text",
    "normalize_operators",
    "normalize_shorthand_env_endings",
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
    "REF_COMMAND_RE",
    "LATEX_COMMAND_TOKEN_MAP",
    "has_unescaped_comment",
    "is_position_commented",
    "join_spaced_letters",
    "replace_latex_command",
    "split_statement_and_proof",
    "split_statement_and_proof_with_offset",
    "strip_citations_and_refs",
    "strip_latex_comments",
    "strip_latex_delimiters",
    "strip_remaining_latex",
    "should_skip_semantic_citation_parse",
    "unwrap_format_commands",
]
