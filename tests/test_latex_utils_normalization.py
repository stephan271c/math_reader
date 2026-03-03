from __future__ import annotations

from latex_utils.normalization import (
    normalize_label_canonical,
    normalize_label_verbatim,
    normalize_reference_label_canonical,
    normalize_reference_label_verbatim,
    normalize_type,
)


def test_normalize_type_aliases_and_plural() -> None:
    assert normalize_type("Thm.") == "theorem"
    assert normalize_type("Corollaries") == "corollary"
    assert normalize_type("assump") == "assumption"


def test_label_normalization_modes() -> None:
    assert normalize_label_canonical(" (Thm.LD) ") == "thm.ld"
    assert normalize_label_verbatim(" (Thm.LD) ") == "Thm.LD"


def test_reference_normalization_strips_subitem_and_preserves_mode() -> None:
    assert normalize_reference_label_canonical("A.2 (i)") == "a.2"
    assert normalize_reference_label_verbatim("A.2 (i)") == "A.2"
