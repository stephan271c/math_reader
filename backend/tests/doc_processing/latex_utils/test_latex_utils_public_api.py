from __future__ import annotations

import doc_processing.latex_utils as latex_utils
from doc_processing.latex_utils.references import normalization, parsing, policy
from doc_processing.latex_utils.references import parsing as reference_parsing
from doc_processing.latex_utils.statements import shorthand
from doc_processing.latex_utils.syntax import environments, text

LABEL_RE = latex_utils.LABEL_RE
RE = latex_utils.RE


def test_public_facade_exports_stable_latex_helper_names() -> None:
    assert latex_utils.ReferencePolicy is policy.ReferencePolicy
    assert (
        latex_utils.normalize_reference_label_canonical
        is normalization.normalize_reference_label_canonical
    )
    assert latex_utils.parse_equation_labels is parsing.parse_equation_labels
    assert latex_utils.normalize_latex_text.__module__.endswith(".syntax.text")
    assert latex_utils.normalize_latex_structure_aliases.__module__.endswith(
        ".statements.aliases"
    )
    assert RE is text.RE
    assert LABEL_RE is latex_utils.LABEL_RE


def test_canonical_subpackages_expose_supported_parser_entrypoints() -> None:
    assert reference_parsing.parse_equation_labels is parsing.parse_equation_labels
    assert shorthand.normalize_shorthand_env_endings.__module__.endswith(
        ".statements.shorthand"
    )
    assert environments.scan_latex_document.__module__.endswith(".syntax.environments")
