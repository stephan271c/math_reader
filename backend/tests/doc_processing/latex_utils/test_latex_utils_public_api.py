from __future__ import annotations

from doc_processing.latex_utils.references import normalization, parsing, policy
from doc_processing.latex_utils.references import parsing as reference_parsing
from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.statements import shorthand
from doc_processing.latex_utils.statements.aliases import (
    normalize_latex_structure_aliases,
)
from doc_processing.latex_utils.syntax import environments, text
from doc_processing.latex_utils.syntax.text import RE


def test_canonical_modules_expose_supported_latex_helper_names() -> None:
    assert policy.ReferencePolicy.__module__.endswith(".references.policy")
    assert normalization.normalize_reference_label_canonical.__module__.endswith(
        ".references.normalization"
    )
    assert parsing.parse_equation_labels.__module__.endswith(".references.parsing")
    assert text.normalize_latex_text.__module__.endswith(".syntax.text")
    assert normalize_latex_structure_aliases.__module__.endswith(".statements.aliases")
    assert RE is text.RE
    assert LABEL_RE.__class__.__name__ == "Pattern"


def test_canonical_modules_execute_supported_latex_helpers() -> None:
    assert (
        normalization.normalize_reference_label_canonical("  (Thm:Main.(a))  ")
        == "thm:main"
    )
    assert parsing.parse_equation_labels(
        "Eq. (1.2), (1.3)",
        normalize_reference_label_fn=normalization.normalize_reference_label_canonical,
    ) == ["1.2", "1.3"]
    assert (
        text.normalize_latex_text(
            r"Let $\alpha <= \beta$ and \mathrm{Rank}(A) >= 1. % comment"
        )
        == "let alpha le beta and rank a ge 1"
    )

    match = LABEL_RE.search(r"\label{Thm:Main-1}")
    assert match is not None
    assert match.group(1) == "Thm:Main-1"


def test_canonical_subpackages_expose_supported_parser_entrypoints() -> None:
    assert reference_parsing.parse_equation_labels is parsing.parse_equation_labels
    assert shorthand.normalize_shorthand_env_endings.__module__.endswith(
        ".statements.shorthand"
    )
    assert environments.scan_latex_document.__module__.endswith(".syntax.environments")
