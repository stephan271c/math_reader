"""Canonical statement type names and their LaTeX environment aliases."""

from __future__ import annotations

import re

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

TYPE_ALIASES.update(
    {
        "assump": "assumption",
        "coro": "corollary",
    }
)

ABSOLUTE_TYPE_GROUP = "|".join(sorted(TYPE_ALIASES.keys(), key=len, reverse=True))

ALL_ENV_NAMES: list[str] = []
for env_names in STATEMENT_ENVIRONMENTS.values():
    ALL_ENV_NAMES.extend(env_names)

ENV_TO_TYPE: dict[str, str] = {}
for canonical, variants in STATEMENT_ENVIRONMENTS.items():
    for variant in variants:
        ENV_TO_TYPE[variant] = canonical

STATEMENT_DELIMITER_RE = re.compile(
    r"\\(?:begin|end)\{(?:"
    + "|".join(re.escape(name) for name in ALL_ENV_NAMES)
    + r"|proof\*?)\}",
    re.IGNORECASE,
)


__all__ = [
    "ABSOLUTE_TYPE_GROUP",
    "ALL_ENV_NAMES",
    "ENV_TO_TYPE",
    "STATEMENT_DELIMITER_RE",
    "STATEMENT_ENVIRONMENTS",
    "TYPE_ALIASES",
]
