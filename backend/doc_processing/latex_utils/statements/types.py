"""Canonical statement type names and their LaTeX environment aliases."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import TypedDict, cast


class _StatementTypeRow(TypedDict):
    canonical: str
    aliases: list[str]
    environment_aliases: list[str]


class _StatementTypeVocabulary(TypedDict):
    profile_id: str
    identifier_kinds: list[str]
    edit_distance: dict[str, int | bool]
    types: list[_StatementTypeRow]


STATEMENT_TYPE_VOCABULARY = cast(
    _StatementTypeVocabulary,
    json.loads(Path(__file__).with_name("statement_types.json").read_text()),
)
STATEMENT_TYPE_PROFILE_ID = STATEMENT_TYPE_VOCABULARY["profile_id"]
STATEMENT_NAME_IDENTIFIER_KINDS = tuple(STATEMENT_TYPE_VOCABULARY["identifier_kinds"])
STATEMENT_TYPE_EDIT_DISTANCE = STATEMENT_TYPE_VOCABULARY["edit_distance"]
CANONICAL_STATEMENT_TYPES = tuple(
    row["canonical"] for row in STATEMENT_TYPE_VOCABULARY["types"]
)
STATEMENT_ENVIRONMENTS = {
    row["canonical"]: [row["canonical"], *row["environment_aliases"]]
    for row in STATEMENT_TYPE_VOCABULARY["types"]
}

TYPE_ALIASES: dict[str, str] = {}
for row in STATEMENT_TYPE_VOCABULARY["types"]:
    TYPE_ALIASES[row["canonical"]] = row["canonical"]
    for alias in row["aliases"]:
        TYPE_ALIASES[alias] = row["canonical"]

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
    "CANONICAL_STATEMENT_TYPES",
    "ENV_TO_TYPE",
    "STATEMENT_DELIMITER_RE",
    "STATEMENT_ENVIRONMENTS",
    "STATEMENT_NAME_IDENTIFIER_KINDS",
    "STATEMENT_TYPE_EDIT_DISTANCE",
    "STATEMENT_TYPE_PROFILE_ID",
    "STATEMENT_TYPE_VOCABULARY",
    "TYPE_ALIASES",
]
