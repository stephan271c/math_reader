"""Canonical statement type aliases shared across pipeline stages."""

from __future__ import annotations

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

