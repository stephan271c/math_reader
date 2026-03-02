"""Parsing and reference-linking helpers for statement extraction."""

from __future__ import annotations

from .bibliography import extract_bibliography_registry
from .cleanup import _strip_internal_statement_fields
from .environment_discovery import discover_statement_environments
from .equation_candidates import extract_equation_candidates
from .non_math_labels import collect_non_math_label_objects, collect_non_math_label_scopes
from .policy import ReferencePolicy, build_reference_policy
from .reference_extraction import extract_references_from_text
from .reference_linking import link_references
from .statement_extraction import _collect_blocked_spans, parse_statements
from .text_utils import normalize_shorthand_env_endings

__all__ = [
    "ReferencePolicy",
    "_collect_blocked_spans",
    "_strip_internal_statement_fields",
    "build_reference_policy",
    "collect_non_math_label_objects",
    "collect_non_math_label_scopes",
    "discover_statement_environments",
    "extract_bibliography_registry",
    "extract_equation_candidates",
    "extract_references_from_text",
    "link_references",
    "normalize_shorthand_env_endings",
    "parse_statements",
]
