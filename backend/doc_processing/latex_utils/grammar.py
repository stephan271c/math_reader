"""Shared LaTeX grammar fragments and derived regexes."""

from __future__ import annotations

import re

from .core import STATEMENT_ENVIRONMENTS

ALL_ENV_NAMES: list[str] = []
for env_names in STATEMENT_ENVIRONMENTS.values():
    ALL_ENV_NAMES.extend(env_names)

ENV_TO_TYPE: dict[str, str] = {}
for canonical, variants in STATEMENT_ENVIRONMENTS.items():
    for variant in variants:
        ENV_TO_TYPE[variant] = canonical

EQUATION_LABEL_GROUP = r"(?:[A-Za-z]?\d+(?:\.\d+)+|[A-Za-z]\.\d+(?:\.\d+)*)"
BRACKET_GROUP_RE = re.compile(r"\[([^\]]+)\]")

PROOF_MARKERS = (
    re.compile(r"\\begin\{proof\*?\}", re.IGNORECASE),
    re.compile(r"\\proof\b", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*proof\.?(?=\s|$)", re.IGNORECASE),
)

END_COMMAND_TO_ENV = {
    "et": "theorem",
    "el": "lemma",
    "ep": "proposition",
    "ec": "corollary",
    "ed": "definition",
}

EQUATION_ENV_PATTERN = re.compile(
    r"\\begin\{(?P<env>equation|align|alignat|flalign|gather|gathered|multline|split|aligned|eqnarray|displaymath|ieeeeqnarray)(?P<star>\*?)\}"
    r"(?P<body>.*?)"
    r"\\end\{(?P=env)(?P=star)\}",
    re.DOTALL | re.IGNORECASE,
)
TAG_RE = re.compile(r"\\tag\*?\{([^}]*)\}")
EQUATION_MENTION_RE = re.compile(
    r"(?:\b(?:Eq(?:uation)?|System|Formula|Identity|Estimate)s?\.?\s*)?"
    rf"\(\s*{EQUATION_LABEL_GROUP}\s*\)"
    rf"(?:\s*\(\s*[a-zivxlcdm]+\s*\))?"
    rf"(?:\s*(?:,|and|or|-)\s*\(\s*{EQUATION_LABEL_GROUP}\s*\)\s*(?:\(\s*[a-zivxlcdm]+\s*\))?)*",
    re.IGNORECASE,
)

NEWTHEOREM_RE = re.compile(
    r"\\newtheorem\*?\{(?P<env>[^}]+)\}"
    r"(?:\[[^\]]+\])?"
    r"\{(?P<title>[^}]*)\}"
    r"(?:\[[^\]]+\])?",
    re.IGNORECASE,
)
DECLARETHEOREM_RE = re.compile(
    r"\\declaretheorem(?:\[(?P<options>[^\]]*)\])?\{(?P<env>[^}]+)\}",
    re.IGNORECASE,
)
DECLARETHEOREM_NAME_RE = re.compile(
    r"(?:^|,)\s*name\s*=\s*(?P<value>\{[^{}]*\}|[^,\]]+)",
    re.IGNORECASE,
)
SPNEWTHEOREM_RE = re.compile(
    r"\\spnewtheorem\*?\{(?P<env>[^}]+)\}\{(?P<title>[^}]*)\}",
    re.IGNORECASE,
)
NEWMDTHEOREMENV_RE = re.compile(
    r"\\newmdtheoremenv\*?"
    r"(?:\[[^\]]+\])?"
    r"\{(?P<env>[^}]+)\}"
    r"(?:\[[^\]]+\])?"
    r"\{(?P<title>[^}]*)\}"
    r"(?:\[[^\]]+\])?",
    re.IGNORECASE,
)

STATEMENT_DELIMITER_RE = re.compile(
    r"\\(?:begin|end)\{(?:"
    + "|".join(re.escape(name) for name in ALL_ENV_NAMES)
    + r"|proof\*?)\}",
    re.IGNORECASE,
)

__all__ = [
    "ALL_ENV_NAMES",
    "BRACKET_GROUP_RE",
    "DECLARETHEOREM_NAME_RE",
    "DECLARETHEOREM_RE",
    "END_COMMAND_TO_ENV",
    "ENV_TO_TYPE",
    "EQUATION_ENV_PATTERN",
    "EQUATION_LABEL_GROUP",
    "EQUATION_MENTION_RE",
    "NEWTHEOREM_RE",
    "NEWMDTHEOREMENV_RE",
    "PROOF_MARKERS",
    "SPNEWTHEOREM_RE",
    "STATEMENT_DELIMITER_RE",
    "TAG_RE",
]
