"""Shared LaTeX normalization and reference parsing helpers."""

from .references.commands import BIBITEM_RE, CITE_COMMAND_RE, LABEL_RE, REF_COMMAND_RE
from .references.policy import ReferencePolicy, build_reference_policy
from .statements.types import ABSOLUTE_TYPE_GROUP, STATEMENT_ENVIRONMENTS, TYPE_ALIASES
from .references.bibliography import extract_bibliography_registry
from .statements.discovery import discover_statement_environments
from .references.labels import (
    FIGURE_CONTEXT_RE,
    ITEM_CONTEXT_RE,
    NON_MATH_LABEL_PREFIXES,
    NON_MATH_REASON_PRIORITY,
    SECTION_CONTEXT_RE,
    TABLE_CONTEXT_RE,
    TYPE_LABEL_PREFIX_RE,
    infer_non_math_label_reason,
    parse_typed_label_suffix,
)
from .references.normalization import (
    normalize_label_canonical,
    normalize_label_verbatim,
    normalize_reference_label_canonical,
    normalize_reference_label_verbatim,
    normalize_type,
)
from .references.mentions import TEXTUAL_LABEL_TOKEN, extract_references_from_text
from .references.expansion import (
    expand_grouped_reference,
    split_grouped_reference_units,
)
from .syntax.text import (
    LATEX_COMMAND_TOKEN_MAP,
    RE,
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
from .syntax.comments import has_unescaped_comment, is_position_commented
from .statements.proof import (
    extract_trailing_proof,
    extract_trailing_proof_with_offset,
    find_first_proof_marker,
    split_statement_and_proof,
    split_statement_and_proof_with_offset,
)
from .statements.aliases import (
    expand_environment_aliases,
    normalize_latex_structure_aliases,
)
from .statements.shorthand import normalize_shorthand_env_endings
from .references.parsing import (
    extract_citation_items,
    extract_citation_token,
    extract_locator_from_citation_group,
    find_absolute_references,
    parse_assumption_labels,
    parse_absolute_reference,
    parse_citation_command_items,
    parse_citation_groups,
    parse_equation_labels,
    parse_pure_citation,
    parse_sub_locator,
    should_skip_semantic_citation_parse,
)
from .references.semantics import (
    enrich_reference_classification,
    expand_reference_variants,
    merge_citation_items,
    parse_citation_statement_details,
    parse_citation_statement_name,
)

__all__ = [
    "ABSOLUTE_TYPE_GROUP",
    "BIBITEM_RE",
    "CITE_COMMAND_RE",
    "FIGURE_CONTEXT_RE",
    "ITEM_CONTEXT_RE",
    "NON_MATH_LABEL_PREFIXES",
    "NON_MATH_REASON_PRIORITY",
    "ReferencePolicy",
    "SECTION_CONTEXT_RE",
    "STATEMENT_ENVIRONMENTS",
    "TABLE_CONTEXT_RE",
    "TEXTUAL_LABEL_TOKEN",
    "TYPE_LABEL_PREFIX_RE",
    "TYPE_ALIASES",
    "build_reference_policy",
    "discover_statement_environments",
    "enrich_reference_classification",
    "extract_bibliography_registry",
    "extract_citation_items",
    "extract_citation_token",
    "extract_locator_from_citation_group",
    "extract_references_from_text",
    "expand_grouped_reference",
    "expand_environment_aliases",
    "expand_reference_variants",
    "extract_trailing_proof",
    "extract_trailing_proof_with_offset",
    "find_absolute_references",
    "find_first_proof_marker",
    "infer_non_math_label_reason",
    "LABEL_RE",
    "normalize_label_canonical",
    "normalize_label_verbatim",
    "normalize_latex_text",
    "normalize_latex_structure_aliases",
    "normalize_operators",
    "normalize_shorthand_env_endings",
    "normalize_reference_label_canonical",
    "normalize_reference_label_verbatim",
    "normalize_type",
    "parse_absolute_reference",
    "parse_assumption_labels",
    "parse_citation_command_items",
    "parse_citation_groups",
    "parse_equation_labels",
    "parse_typed_label_suffix",
    "parse_pure_citation",
    "parse_sub_locator",
    "REF_COMMAND_RE",
    "LATEX_COMMAND_TOKEN_MAP",
    "RE",
    "has_unescaped_comment",
    "is_position_commented",
    "join_spaced_letters",
    "merge_citation_items",
    "replace_latex_command",
    "parse_citation_statement_details",
    "parse_citation_statement_name",
    "split_statement_and_proof",
    "split_statement_and_proof_with_offset",
    "split_grouped_reference_units",
    "strip_citations_and_refs",
    "strip_latex_comments",
    "strip_latex_delimiters",
    "strip_remaining_latex",
    "should_skip_semantic_citation_parse",
    "unwrap_format_commands",
]
