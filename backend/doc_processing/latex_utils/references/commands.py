"""Shared LaTeX command regexes for labels, references, and citations."""

from __future__ import annotations

import re

LABEL_RE = re.compile(r"\\label\s*\{([^}]*)\}")
BIBITEM_RE = re.compile(r"\\bibitem\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")
REF_COMMAND_RE = re.compile(
    r"\\(?P<cmd>eqref|ref|cref|Cref|autoref|vref|Vref)(?P<star>\*)?"
    r"\s*\{(?P<labels>[^}]*)\}"
)
CITE_COMMAND_RE = re.compile(
    r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)?(?:\[[^\]]*\]\s*)?\{(?P<keys>[^}]*)\}"
)


__all__ = [
    "BIBITEM_RE",
    "CITE_COMMAND_RE",
    "LABEL_RE",
    "REF_COMMAND_RE",
]
