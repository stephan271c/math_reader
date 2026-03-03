from __future__ import annotations

from latex_utils.normalization import (
    normalize_reference_label_canonical,
    normalize_reference_label_verbatim,
    normalize_type,
)
from latex_utils.reference_parsing import (
    find_absolute_references,
    parse_absolute_reference,
    parse_bracket_citation_items,
    parse_equation_labels,
)


def test_parse_absolute_reference_supports_mode_specific_label_normalization() -> None:
    canonical = parse_absolute_reference(
        "See Thm. A.2(i)",
        normalize_type_fn=normalize_type,
        normalize_reference_label_fn=normalize_reference_label_canonical,
    )
    verbatim = parse_absolute_reference(
        "See Thm. A.2(i)",
        normalize_type_fn=normalize_type,
        normalize_reference_label_fn=normalize_reference_label_verbatim,
    )

    assert canonical == ("theorem", "a.2")
    assert verbatim == ("theorem", "A.2")


def test_find_absolute_references_guarded_ignores_cite_commands() -> None:
    refs = find_absolute_references(
        r"\cite{thm.2.1} and Theorem 2.1",
        mode="guarded",
        normalize_type_fn=normalize_type,
        normalize_reference_label_fn=normalize_reference_label_canonical,
    )
    assert len(refs) == 1
    assert refs[0]["parsed_type"] == "theorem"
    assert refs[0]["parsed_label"] == "2.1"


def test_parse_equation_labels_uses_given_normalizer() -> None:
    canonical = parse_equation_labels(
        "(A.2)(i)",
        normalize_reference_label_fn=normalize_reference_label_canonical,
    )
    verbatim = parse_equation_labels(
        "(A.2)(i)",
        normalize_reference_label_fn=normalize_reference_label_verbatim,
    )

    assert canonical == ["a.2"]
    assert verbatim == ["A.2"]


def test_parse_bracket_citation_items() -> None:
    assert parse_bracket_citation_items("[AB16, 12, nope-!, CD-7]") == ["AB16", "12", "CD-7"]
