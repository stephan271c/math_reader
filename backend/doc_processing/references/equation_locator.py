"""Typed parsing and canonicalization for visible equation locators."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)

EquationLocatorSurfaceKind = Literal[
    "explicit_equation",
    "bare_parenthetical",
    "tex_tag",
]

_EQUATION_NUMBER = r"(?:[A-Za-z]?\d+(?:\.\d+)*|[A-Za-z]\.\d+(?:\.\d+)*)"
_TEX_TAG_RE = re.compile(
    rf"\\tag\*?\{{\s*(?P<label>{_EQUATION_NUMBER})\s*\}}",
    re.IGNORECASE,
)
_PAREN_FULL_RE = re.compile(
    rf"^\s*\(\s*(?P<label>{_EQUATION_NUMBER})\s*\)\s*$",
    re.IGNORECASE,
)
_EXPLICIT_RE = re.compile(
    rf"\b(?:Eq(?:uation)?|System|Formula|Identity|Estimate)s?\.?\s*"
    rf"\(?\s*(?P<label>{_EQUATION_NUMBER})\s*\)?",
    re.IGNORECASE,
)
_NUMBER_FULL_RE = re.compile(rf"^\s*(?P<label>{_EQUATION_NUMBER})\s*$", re.I)


@dataclass(frozen=True, slots=True)
class EquationLocator:
    """One canonical equation identity with its visible surface provenance."""

    canonical_label: str
    raw_surface: str
    surface_kind: EquationLocatorSurfaceKind

    def to_payload(self) -> dict[str, str]:
        return {
            "canonical_label": self.canonical_label,
            "raw_surface": self.raw_surface,
            "surface_kind": self.surface_kind,
        }


def parse_equation_locator(
    raw_surface: Any,
    *,
    equation_typed: bool = False,
) -> EquationLocator | None:
    """Parse one locator without classifying arbitrary ``(number)`` prose.

    TeX tags and explicit equation wording are independently sufficient. A bare
    parenthetical or plain stored number requires an already established equation
    context, such as an extraction field typed as an equation reference.
    """

    if not isinstance(raw_surface, str) or not raw_surface.strip():
        return None
    text = raw_surface.strip()

    tag = _TEX_TAG_RE.fullmatch(text) or _TEX_TAG_RE.search(text)
    if tag is not None:
        kind: EquationLocatorSurfaceKind = "tex_tag"
        candidate = tag.group("label")
        text = tag.group(0).strip()
    else:
        explicit = _EXPLICIT_RE.fullmatch(text)
        if explicit is None:
            explicit = _EXPLICIT_RE.search(text)
        if explicit is not None:
            kind = "explicit_equation"
            candidate = explicit.group("label")
            text = explicit.group(0).strip()
        else:
            parenthetical = _PAREN_FULL_RE.fullmatch(text)
            if parenthetical is not None:
                if not equation_typed:
                    return None
                kind = "bare_parenthetical"
                candidate = parenthetical.group("label")
            else:
                number = _NUMBER_FULL_RE.fullmatch(text)
                if number is None or not equation_typed:
                    return None
                kind = "explicit_equation"
                candidate = number.group("label")

    canonical = normalize_reference_label_canonical(candidate)
    if canonical is None:
        return None
    return EquationLocator(
        canonical_label=canonical,
        raw_surface=text,
        surface_kind=kind,
    )


def canonical_equation_label(raw_surface: Any) -> str | None:
    """Canonicalize trusted equation storage forms, including tags and parens."""

    locator = parse_equation_locator(raw_surface, equation_typed=True)
    return locator.canonical_label if locator is not None else None


__all__ = [
    "EquationLocator",
    "EquationLocatorSurfaceKind",
    "canonical_equation_label",
    "parse_equation_locator",
]
