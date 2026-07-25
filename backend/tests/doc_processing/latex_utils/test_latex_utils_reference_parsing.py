from __future__ import annotations

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
    normalize_reference_label_verbatim,
    normalize_type,
)
from doc_processing.latex_utils.references.parsing import (
    parse_absolute_reference,
    parse_equation_labels,
    parse_sub_locator,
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


def test_parse_equation_labels_accepts_explicit_simple_but_not_arbitrary_prose() -> (
    None
):
    normalize = lambda value: str(value).strip().lower()  # noqa: E731

    assert parse_equation_labels(
        "Equation (4)", normalize_reference_label_fn=normalize
    ) == ["4"]
    assert (
        parse_equation_labels(
            "we repeat this argument (4) times",
            normalize_reference_label_fn=normalize,
        )
        == []
    )
    assert parse_equation_labels("(4)", normalize_reference_label_fn=normalize) == []
    assert parse_equation_labels(
        "(4)",
        normalize_reference_label_fn=normalize,
        equation_typed=True,
    ) == ["4"]


def test_parse_sub_locator_extracts_item_marker() -> None:
    assert parse_sub_locator("Lemma 4, item iii)") == "item iii"
