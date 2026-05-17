"""Shared core definitions for LaTeX parsing helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

STATEMENT_ENVIRONMENTS = {
    "definition": ["definition", "defn", "def"],
    "notation": ["notation", "notn"],
    "algorithm": ["algorithm", "alg", "algo"],
    "example": ["example", "ex"],
    "exercise": ["exercise"],
    "problem": ["problem", "prob"],
    "remark": ["remark", "rem"],
    "observation": ["observation", "obs"],
    "assumption": ["assumption"],
    "lemma": ["lemma", "lem"],
    "proposition": ["proposition", "prop"],
    "theorem": ["theorem", "thm"],
    "corollary": ["corollary", "cor"],
    "conjecture": ["conjecture", "conj"],
    "claim": ["claim"],
}

TYPE_ALIASES: dict[str, str] = {}
for canonical, variants in STATEMENT_ENVIRONMENTS.items():
    TYPE_ALIASES[canonical] = canonical
    for variant in variants:
        TYPE_ALIASES[variant] = canonical

# Additional shorthand observed in textual references and theorem titles.
TYPE_ALIASES.update(
    {
        "assump": "assumption",
        "coro": "corollary",
    }
)

ABSOLUTE_TYPE_GROUP = "|".join(sorted(TYPE_ALIASES.keys(), key=len, reverse=True))

LABEL_RE = re.compile(r"\\label\s*\{([^}]*)\}")
BIBITEM_RE = re.compile(r"\\bibitem\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")
REF_COMMAND_RE = re.compile(
    r"\\(?P<cmd>eqref|ref|cref|Cref|autoref|vref|Vref)\s*\{(?P<labels>[^}]*)\}"
)
CITE_COMMAND_RE = re.compile(
    r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)?(?:\[[^\]]*\]\s*)?\{(?P<keys>[^}]*)\}"
)


@dataclass(frozen=True)
class ReferencePolicy:
    profile: Literal["gold", "legacy"] = "gold"
    enable_bracket_citations: bool = False
    textual_absolute_mode: Literal["guarded", "legacy", "off"] = "guarded"
    reference_scope: Literal["math", "all"] = "math"
    suppress_low_confidence_textual_unlinked: bool = False


def build_reference_policy(
    profile: str,
    *,
    enable_bracket_citations: bool,
    textual_absolute_mode: str | None,
    reference_scope: str | None = None,
    suppress_low_confidence_textual_unlinked: bool = False,
) -> ReferencePolicy:
    if profile == "legacy":
        effective_brackets = True
        effective_textual_mode: Literal["guarded", "legacy", "off"] = "legacy"
    else:
        effective_brackets = False
        effective_textual_mode = "guarded"

    if profile == "gold" and enable_bracket_citations:
        effective_brackets = True

    if textual_absolute_mode is not None:
        if textual_absolute_mode not in {"guarded", "legacy", "off"}:
            raise ValueError(
                f"Unsupported textual absolute mode: {textual_absolute_mode}"
            )
        effective_textual_mode = textual_absolute_mode

    effective_reference_scope: Literal["math", "all"] = "math"
    if reference_scope is not None:
        if reference_scope not in {"math", "all"}:
            raise ValueError(f"Unsupported reference scope: {reference_scope}")
        effective_reference_scope = "all" if reference_scope == "all" else "math"

    return ReferencePolicy(
        profile="legacy" if profile == "legacy" else "gold",
        enable_bracket_citations=effective_brackets,
        textual_absolute_mode=effective_textual_mode,
        reference_scope=effective_reference_scope,
        suppress_low_confidence_textual_unlinked=suppress_low_confidence_textual_unlinked,
    )


__all__ = [
    "ABSOLUTE_TYPE_GROUP",
    "BIBITEM_RE",
    "CITE_COMMAND_RE",
    "LABEL_RE",
    "REF_COMMAND_RE",
    "ReferencePolicy",
    "STATEMENT_ENVIRONMENTS",
    "TYPE_ALIASES",
    "build_reference_policy",
]
