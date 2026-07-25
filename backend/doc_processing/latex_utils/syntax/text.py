"""Shared helpers for LaTeX-oriented text cleanup.

The normalized text is a comparison key, not a reversible representation:
LaTeX commands, citations, references, delimiters, and punctuation are collapsed
to lowercase ASCII-ish tokens where possible.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Mapping
from typing import Any

LATEX_COMMAND_TOKEN_MAP: dict[str, str] = {
    "alpha": "alpha",
    "beta": "beta",
    "gamma": "gamma",
    "delta": "delta",
    "epsilon": "epsilon",
    "varepsilon": "epsilon",
    "zeta": "zeta",
    "eta": "eta",
    "theta": "theta",
    "vartheta": "theta",
    "iota": "iota",
    "kappa": "kappa",
    "lambda": "lambda",
    "mu": "mu",
    "nu": "nu",
    "xi": "xi",
    "pi": "pi",
    "varpi": "pi",
    "rho": "rho",
    "varrho": "rho",
    "sigma": "sigma",
    "varsigma": "sigma",
    "tau": "tau",
    "upsilon": "upsilon",
    "phi": "phi",
    "varphi": "phi",
    "chi": "chi",
    "psi": "psi",
    "omega": "omega",
    "infty": "infty",
    "leq": "le",
    "leqslant": "le",
    "geq": "ge",
    "geqslant": "ge",
}

# Commands in this map denote visible mathematical content rather than TeX
# layout. Callers may opt into these aliases without retaining arbitrary macro
# names such as ``frac``, ``tag``, ``quad``, or document-defined commands.
SEMANTIC_LATEX_COMMAND_TOKEN_MAP: dict[str, str] = {
    **LATEX_COMMAND_TOKEN_MAP,
    "ne": "ne",
    "neq": "ne",
    "le": "le",
    "ge": "ge",
    "lt": "lt",
    "gt": "gt",
    "approx": "approx",
    "propto": "prop",
    "in": "in",
    "notin": "notin",
    "ni": "contains",
    "subset": "subset",
    "subseteq": "subseteq",
    "supset": "supset",
    "supseteq": "supseteq",
    "cap": "cap",
    "cup": "cup",
    "setminus": "setminus",
    "emptyset": "emptyset",
    "varnothing": "emptyset",
    "forall": "forall",
    "exists": "exists",
    "nexists": "notexists",
    "sum": "sum",
    "prod": "prod",
    "coprod": "coprod",
    "int": "int",
    "oint": "oint",
    "sqrt": "sqrt",
    "partial": "partial",
    "nabla": "nabla",
    "lim": "lim",
    "sup": "sup",
    "inf": "inf",
    "max": "max",
    "min": "min",
    "times": "times",
    "div": "div",
    "cdot": "dot",
    "ast": "ast",
    "otimes": "otimes",
    "oplus": "oplus",
    "odot": "odot",
    "pm": "plusminus",
    "mp": "minusplus",
    "to": "to",
    "mapsto": "mapsto",
    "rightarrow": "to",
    "longrightarrow": "to",
    "leftarrow": "from",
    "longleftarrow": "from",
    "leftrightarrow": "iff",
    "longleftrightarrow": "iff",
    "implies": "implies",
    "iff": "iff",
    "land": "and",
    "wedge": "and",
    "lor": "or",
    "vee": "or",
    "neg": "not",
    "lnot": "not",
}

RE = {
    "format_cmd": re.compile(
        r"\\(?:operatorname|mathrm|mathbf|mathit|text|textrm|mathbb|mathcal"
        r"|mathsf|mathtt|boldsymbol|bm|emph)\s*\{([^{}]*)\}"
    ),
    "begin_end": re.compile(r"\\(?:begin|end)\{[^}]+\}"),
    "spaced_letters": re.compile(r"\b(?:[a-zA-Z]\s+){2,}[a-zA-Z]\b"),
    "latex_comment": re.compile(r"(?<!\\)%.*$"),
    "latex_cite": re.compile(r"\\cite[a-zA-Z*]*\{[^}]*\}"),
    "bracket_cite": re.compile(r"\[(?:\s*\d+\s*(?:,\s*\d+\s*)*)\]"),
    "latex_ref": re.compile(
        r"\\(?:eqref|ref|label|thlabel|autoref|cref|Cref|pageref|vref|Vref)"
        r"\*?\s*\{[^}]*\}"
    ),
    "latex_ref_range": re.compile(
        r"\\(?:crefrange|Crefrange|refrange|cpagerefrange|Cpagerefrange)"
        r"\*?\s*\{[^}]*\}\s*\{[^}]*\}"
    ),
    "generic_cmd": re.compile(r"\\([a-zA-Z]+)\*?"),
}


def _unescaped_comment_offset(text: str) -> int | None:
    for idx, ch in enumerate(text):
        if ch != "%":
            continue
        backslashes = 0
        scan = idx - 1
        while scan >= 0 and text[scan] == "\\":
            backslashes += 1
            scan -= 1
        if backslashes % 2 == 0:
            return idx
    return None


def has_unescaped_comment(text: str) -> bool:
    return _unescaped_comment_offset(text) is not None


def replace_latex_command(
    match: re.Match[str],
    *,
    command_token_map: Mapping[str, str] = LATEX_COMMAND_TOKEN_MAP,
) -> str:
    command = match.group(1)
    token = command_token_map.get(command) or command_token_map.get(command.lower(), "")
    return f" {token} " if token else " "


def join_spaced_letters(match: re.Match[str]) -> str:
    return match.group(0).replace(" ", "")


def strip_latex_comments(text: str) -> str:
    """Remove percent comments line-by-line using the package regex policy."""
    return "\n".join(RE["latex_comment"].sub(" ", line) for line in text.splitlines())


def mask_latex_comments(text: str) -> str:
    """Mask comments with spaces while preserving every source offset."""
    chars = list(text)
    offset = 0
    for line in text.splitlines(keepends=True):
        content = line.removesuffix("\n").removesuffix("\r")
        comment_offset = _unescaped_comment_offset(content)
        if comment_offset is not None:
            for index in range(offset + comment_offset, offset + len(content)):
                chars[index] = " "
        offset += len(line)
    return "".join(chars)


def strip_citations_and_refs(text: str) -> str:
    for key in ("latex_cite", "bracket_cite", "latex_ref_range", "latex_ref"):
        text = RE[key].sub(" ", text)
    return text


def strip_latex_delimiters(text: str) -> str:
    for old, new in [
        ("$$", " "),
        ("$", " "),
        ("\\(", " "),
        ("\\)", " "),
        ("\\[", " "),
        ("\\]", " "),
    ]:
        text = text.replace(old, new)
    # Delimiter sizing commands are standalone control words. A plain string
    # replacement corrupts semantic commands such as ``\rightarrow``.
    text = re.sub(r"\\(?:left|right)(?![a-zA-Z])", " ", text)
    text = RE["begin_end"].sub(" ", text)
    return text


def normalize_operators(text: str) -> str:
    return (
        text.replace("\\Longleftrightarrow", " iff ")
        .replace("\\Leftrightarrow", " iff ")
        .replace("\\Longrightarrow", " implies ")
        .replace("\\Rightarrow", " implies ")
        .replace("\\Longleftarrow", " impliedby ")
        .replace("\\Leftarrow", " impliedby ")
        .replace("<=>", " iff ")
        .replace("<->", " iff ")
        .replace("=>", " implies ")
        .replace("->", " to ")
        .replace("!=", " ne ")
        .replace(">=", " ge ")
        .replace("<=", " le ")
        .replace("=<", " le ")
        .replace(">", " gt ")
        .replace("<", " lt ")
    )


def unwrap_format_commands(text: str) -> str:
    prev = None
    while prev != text:
        prev = text
        text = RE["format_cmd"].sub(r" \1 ", text)
    return text


def strip_remaining_latex(
    text: str,
    *,
    command_token_map: Mapping[str, str] = LATEX_COMMAND_TOKEN_MAP,
) -> str:
    text = RE["generic_cmd"].sub(
        lambda match: replace_latex_command(match, command_token_map=command_token_map),
        text,
    )
    text = re.sub(r"\\[,;:!]", " ", text)
    text = re.sub(r"\\.", " ", text)
    text = text.replace("_", " ").replace("{", " ").replace("}", " ")
    return text


def normalize_latex_text(
    text: Any,
    *,
    preprocess: Callable[[str], str] | None = None,
    command_token_map: Mapping[str, str] = LATEX_COMMAND_TOKEN_MAP,
) -> str:
    """Return a lossy canonical text key for LaTeX-derived content."""
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    if preprocess is not None:
        normalized = preprocess(normalized)
    else:
        normalized = strip_latex_comments(normalized)
    normalized = strip_citations_and_refs(normalized)
    normalized = normalize_operators(normalized)
    normalized = normalized.lower().replace("\n", " ")
    normalized = strip_latex_delimiters(normalized)
    normalized = unwrap_format_commands(normalized)
    normalized = strip_remaining_latex(normalized, command_token_map=command_token_map)
    normalized = RE["spaced_letters"].sub(join_spaced_letters, normalized)
    normalized = re.sub(r"[^a-z0-9_]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


__all__ = [
    "LATEX_COMMAND_TOKEN_MAP",
    "SEMANTIC_LATEX_COMMAND_TOKEN_MAP",
    "RE",
    "has_unescaped_comment",
    "join_spaced_letters",
    "mask_latex_comments",
    "normalize_latex_text",
    "normalize_operators",
    "replace_latex_command",
    "strip_citations_and_refs",
    "strip_latex_comments",
    "strip_latex_delimiters",
    "strip_remaining_latex",
    "unwrap_format_commands",
]
