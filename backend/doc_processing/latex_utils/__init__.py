"""Shared LaTeX normalization and reference parsing helpers."""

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

# Compatibility only. New code should import focused latex_utils submodules.
_LAZY_EXPORTS = {
    "BIBITEM_RE": (".references.commands", "BIBITEM_RE"),
    "CITE_COMMAND_RE": (".references.commands", "CITE_COMMAND_RE"),
    "LABEL_RE": (".references.commands", "LABEL_RE"),
    "REF_COMMAND_RE": (".references.commands", "REF_COMMAND_RE"),
    "ReferencePolicy": (".references.policy", "ReferencePolicy"),
    "build_reference_policy": (".references.policy", "build_reference_policy"),
    "extract_bibliography_registry": (
        ".references.bibliography",
        "extract_bibliography_registry",
    ),
    "FIGURE_CONTEXT_RE": (".references.labels", "FIGURE_CONTEXT_RE"),
    "ITEM_CONTEXT_RE": (".references.labels", "ITEM_CONTEXT_RE"),
    "NON_MATH_LABEL_PREFIXES": (".references.labels", "NON_MATH_LABEL_PREFIXES"),
    "NON_MATH_REASON_PRIORITY": (
        ".references.labels",
        "NON_MATH_REASON_PRIORITY",
    ),
    "SECTION_CONTEXT_RE": (".references.labels", "SECTION_CONTEXT_RE"),
    "TABLE_CONTEXT_RE": (".references.labels", "TABLE_CONTEXT_RE"),
    "TYPE_LABEL_PREFIX_RE": (".references.labels", "TYPE_LABEL_PREFIX_RE"),
    "infer_non_math_label_reason": (
        ".references.labels",
        "infer_non_math_label_reason",
    ),
    "parse_typed_label_suffix": (".references.labels", "parse_typed_label_suffix"),
    "normalize_label_canonical": (
        ".references.normalization",
        "normalize_label_canonical",
    ),
    "normalize_label_verbatim": (
        ".references.normalization",
        "normalize_label_verbatim",
    ),
    "normalize_reference_label_canonical": (
        ".references.normalization",
        "normalize_reference_label_canonical",
    ),
    "normalize_reference_label_verbatim": (
        ".references.normalization",
        "normalize_reference_label_verbatim",
    ),
    "normalize_type": (".references.normalization", "normalize_type"),
    "TEXTUAL_LABEL_TOKEN": (".references.mentions", "TEXTUAL_LABEL_TOKEN"),
    "extract_references_from_text": (
        ".references.mentions",
        "extract_references_from_text",
    ),
    "expand_grouped_reference": (
        ".references.expansion",
        "expand_grouped_reference",
    ),
    "split_grouped_reference_units": (
        ".references.expansion",
        "split_grouped_reference_units",
    ),
    "extract_citation_items": (".references.parsing", "extract_citation_items"),
    "extract_citation_token": (".references.parsing", "extract_citation_token"),
    "extract_locator_from_citation_group": (
        ".references.parsing",
        "extract_locator_from_citation_group",
    ),
    "find_absolute_references": (".references.parsing", "find_absolute_references"),
    "parse_assumption_labels": (".references.parsing", "parse_assumption_labels"),
    "parse_absolute_reference": (".references.parsing", "parse_absolute_reference"),
    "parse_citation_command_items": (
        ".references.parsing",
        "parse_citation_command_items",
    ),
    "parse_citation_groups": (".references.parsing", "parse_citation_groups"),
    "parse_equation_labels": (".references.parsing", "parse_equation_labels"),
    "parse_pure_citation": (".references.parsing", "parse_pure_citation"),
    "parse_sub_locator": (".references.parsing", "parse_sub_locator"),
    "should_skip_semantic_citation_parse": (
        ".references.parsing",
        "should_skip_semantic_citation_parse",
    ),
    "enrich_reference_classification": (
        ".references.semantics",
        "enrich_reference_classification",
    ),
    "expand_reference_variants": (
        ".references.semantics",
        "expand_reference_variants",
    ),
    "merge_citation_items": (".references.semantics", "merge_citation_items"),
    "parse_citation_statement_details": (
        ".references.semantics",
        "parse_citation_statement_details",
    ),
    "parse_citation_statement_name": (
        ".references.semantics",
        "parse_citation_statement_name",
    ),
    "LATEX_COMMAND_TOKEN_MAP": (".syntax.text", "LATEX_COMMAND_TOKEN_MAP"),
    "RE": (".syntax.text", "RE"),
    "join_spaced_letters": (".syntax.text", "join_spaced_letters"),
    "normalize_latex_text": (".syntax.text", "normalize_latex_text"),
    "normalize_operators": (".syntax.text", "normalize_operators"),
    "replace_latex_command": (".syntax.text", "replace_latex_command"),
    "strip_citations_and_refs": (".syntax.text", "strip_citations_and_refs"),
    "strip_latex_comments": (".syntax.text", "strip_latex_comments"),
    "strip_latex_delimiters": (".syntax.text", "strip_latex_delimiters"),
    "strip_remaining_latex": (".syntax.text", "strip_remaining_latex"),
    "unwrap_format_commands": (".syntax.text", "unwrap_format_commands"),
    "has_unescaped_comment": (".syntax.comments", "has_unescaped_comment"),
    "is_position_commented": (".syntax.comments", "is_position_commented"),
    "ABSOLUTE_TYPE_GROUP": (".statements.types", "ABSOLUTE_TYPE_GROUP"),
    "STATEMENT_ENVIRONMENTS": (".statements.types", "STATEMENT_ENVIRONMENTS"),
    "TYPE_ALIASES": (".statements.types", "TYPE_ALIASES"),
    "discover_statement_environments": (
        ".statements.discovery",
        "discover_statement_environments",
    ),
    "extract_trailing_proof": (".statements.proof", "extract_trailing_proof"),
    "extract_trailing_proof_with_offset": (
        ".statements.proof",
        "extract_trailing_proof_with_offset",
    ),
    "find_first_proof_marker": (".statements.proof", "find_first_proof_marker"),
    "split_statement_and_proof": (".statements.proof", "split_statement_and_proof"),
    "split_statement_and_proof_with_offset": (
        ".statements.proof",
        "split_statement_and_proof_with_offset",
    ),
    "expand_environment_aliases": (
        ".statements.aliases",
        "expand_environment_aliases",
    ),
    "normalize_latex_structure_aliases": (
        ".statements.aliases",
        "normalize_latex_structure_aliases",
    ),
    "normalize_shorthand_env_endings": (
        ".statements.shorthand",
        "normalize_shorthand_env_endings",
    ),
}


def __getattr__(name: str):
    try:
        module_name, symbol_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

    from importlib import import_module

    value = getattr(import_module(module_name, __name__), symbol_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
