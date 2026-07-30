"""Statement text normalization used for matching extracted LaTeX statements.

Normalization is intentionally lossy: comments, citations, references, LaTeX
formatting, and leading printed statement labels are removed before comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, ClassVar
import unicodedata

from ..syntax.text import (
    RE,
    SEMANTIC_LATEX_COMMAND_TOKEN_MAP,
    normalize_latex_text,
    strip_latex_comments,
)
from ..syntax.rendered import RENDERED_CHARACTER_TRANSLATION
from .types import STATEMENT_ENVIRONMENTS

# These repository-observed shorthands carry identity in source statements.
# Arbitrary unknown command names are removed from the text key but retained as
# exact-safety evidence; source macro expansion is the correct future boundary
# for understanding document-specific commands.
STATEMENT_LATEX_COMMAND_TOKEN_MAP = {
    **SEMANTIC_LATEX_COMMAND_TOKEN_MAP,
    "n": "n",
    "p": "p",
    "q": "q",
    "r": "r",
    "z": "z",
    "c": "c",
}

STATEMENT_BODY_PROFILE_ID = "statement-body-key-v1"

# Commands omitted from the text key but still relevant to exact identity. The
# canonical families admit known spelling variants without equating unrelated
# structures such as a fraction and a binomial coefficient.
LOSSY_LATEX_COMMAND_FAMILIES = {
    "frac": "fraction",
    "dfrac": "fraction",
    "tfrac": "fraction",
    "binom": "binomial",
    "dbinom": "binomial",
    "tbinom": "binomial",
    "choose": "binomial",
    "hat": "hat",
    "widehat": "hat",
    "bar": "overline",
    "overline": "overline",
    "tilde": "tilde",
    "widetilde": "tilde",
    "vec": "vector",
    "dot": "dot-accent",
    "ddot": "double-dot-accent",
    "underline": "underline",
    "mathbb": "blackboard",
    "mathds": "blackboard",
    "mathcal": "calligraphic",
    "mathfrak": "fraktur",
    "mathbf": "bold",
    "boldsymbol": "bold",
    "bm": "bold",
    "mathrm": "roman",
    "textrm": "roman",
    "mathit": "italic",
    "mathsf": "sans-serif",
    "mathtt": "monospace",
}

_IDENTITY_NEUTRAL_COMMANDS = frozenset(
    {
        "begin",
        "end",
        "left",
        "right",
        "big",
        "bigl",
        "bigr",
        "Big",
        "Bigl",
        "Bigr",
        "bigg",
        "biggl",
        "biggr",
        "Bigg",
        "Biggl",
        "Biggr",
        "quad",
        "qquad",
        "enspace",
        "hspace",
        "vspace",
        "displaystyle",
        "textstyle",
        "scriptstyle",
        "scriptscriptstyle",
        "limits",
        "nolimits",
        "item",
        "tag",
        "notag",
        "nonumber",
        "text",
        "operatorname",
        "emph",
        "textnormal",
        "mbox",
        "label",
        "thlabel",
        "ref",
        "eqref",
        "autoref",
        "cref",
        "Cref",
        "pageref",
        "vref",
        "Vref",
        "crefrange",
        "Crefrange",
        "refrange",
        "cpagerefrange",
        "Cpagerefrange",
    }
)

LEADING_STATEMENT_LABEL_RE = re.compile(
    r"^\s*(?:"
    + "|".join(
        re.escape(name)
        for name in sorted(STATEMENT_ENVIRONMENTS, key=len, reverse=True)
    )
    + r")\s+\d+(?:\.\d+)*(?:\s*\([^)]*\))?\.?\s*",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class StatementBodyKey:
    """Lossy statement-body key plus evidence required for exact-safe use.

    The text alone is suitable for candidate comparison, not exact source
    identity.  ``exact_key`` is available only when every erased command has a
    known semantic family.
    """

    text: str
    lossy_commands: tuple[str, ...]
    unknown_commands: tuple[str, ...]
    profile_id: ClassVar[str] = STATEMENT_BODY_PROFILE_ID

    @property
    def exact_key(self) -> tuple[str, tuple[str, ...]] | None:
        """Return an exact key only when no uninterpreted command was erased."""
        if not self.text or self.unknown_commands:
            return None
        return self.text, self.lossy_commands


StatementNormalization = StatementBodyKey


def _command_evidence(text: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    lossy: list[str] = []
    unknown: list[str] = []
    for match in RE["generic_cmd"].finditer(normalized):
        command = match.group(1)
        if command in STATEMENT_LATEX_COMMAND_TOKEN_MAP or (
            command.lower() in STATEMENT_LATEX_COMMAND_TOKEN_MAP
        ):
            continue
        family = LOSSY_LATEX_COMMAND_FAMILIES.get(command)
        if family is not None:
            lossy.append(family)
            continue
        if command in _IDENTITY_NEUTRAL_COMMANDS or command.startswith("cite"):
            continue
        unknown.append(command)
    return tuple(sorted(lossy)), tuple(sorted(unknown))


def strip_comments_and_labels(text: str) -> str:
    """Remove source-only comments and printed statement headings from text."""
    text = strip_latex_comments(text)
    return LEADING_STATEMENT_LABEL_RE.sub("", text)


def analyze_statement_text(text: Any) -> StatementBodyKey:
    """Normalize a statement while retaining evidence erased from its text key."""
    lossy_commands, unknown_commands = _command_evidence(text)
    rendered_equivalent_text = unicodedata.normalize("NFKC", str(text or "")).translate(
        RENDERED_CHARACTER_TRANSLATION
    )
    normalized = normalize_latex_text(
        rendered_equivalent_text,
        preprocess=strip_comments_and_labels,
        command_token_map=STATEMENT_LATEX_COMMAND_TOKEN_MAP,
    )
    return StatementBodyKey(normalized, lossy_commands, unknown_commands)


def normalize_statement_text(text: Any) -> str:
    """Return a semantic comparison key for statement body text."""
    return analyze_statement_text(text).text


__all__ = [
    "LEADING_STATEMENT_LABEL_RE",
    "LOSSY_LATEX_COMMAND_FAMILIES",
    "STATEMENT_LATEX_COMMAND_TOKEN_MAP",
    "STATEMENT_BODY_PROFILE_ID",
    "StatementBodyKey",
    "StatementNormalization",
    "analyze_statement_text",
    "normalize_statement_text",
    "strip_comments_and_labels",
]
