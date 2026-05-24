"""LaTeX parsing and reference-linking helpers for statement extraction."""

from __future__ import annotations

from importlib import import_module

__all__ = [
    "ReferencePolicy",
    "_collect_blocked_spans",
    "_strip_internal_statement_fields",
    "build_reference_policy",
    "build_global_label_index",
    "collect_non_math_label_objects",
    "collect_non_math_label_scopes",
    "discover_statement_environments",
    "extract_bibliography_registry",
    "extract_equation_candidates",
    "extract_references_from_text",
    "link_references",
    "normalize_latex_structure_aliases",
    "normalize_shorthand_env_endings",
    "parse_statements",
]

_EXPORT_MODULES = {
    "ReferencePolicy": "doc_processing.latex_utils.references.policy",
    "build_reference_policy": "doc_processing.latex_utils.references.policy",
    "build_global_label_index": ".label_index",
    "_collect_blocked_spans": ".statement_extraction",
    "_strip_internal_statement_fields": ".cleanup",
    "collect_non_math_label_objects": ".non_math_labels",
    "collect_non_math_label_scopes": ".non_math_labels",
    "discover_statement_environments": "doc_processing.latex_utils.statements.discovery",
    "extract_bibliography_registry": "doc_processing.latex_utils.references.bibliography",
    "extract_equation_candidates": ".equation_candidates",
    "extract_references_from_text": "doc_processing.latex_utils.references.mentions",
    "link_references": ".reference_linking",
    "normalize_latex_structure_aliases": "doc_processing.latex_utils.statements.aliases",
    "normalize_shorthand_env_endings": "doc_processing.latex_utils.statements.shorthand",
    "parse_statements": ".statement_extraction",
}


def __getattr__(name: str):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = (
        import_module(module_name, __name__)
        if module_name.startswith(".")
        else import_module(module_name)
    )
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
