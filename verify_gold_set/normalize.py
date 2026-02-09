from __future__ import annotations

import re
import unicodedata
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

RE = {
    "format_cmd": re.compile(
        r"\\(?:operatorname|mathrm|mathbf|mathit|text|textrm|mathbb|mathcal"
        r"|mathsf|mathtt|boldsymbol|bm|emph)\s*\{([^{}]*)\}"
    ),
    "begin_end": re.compile(r"\\(?:begin|end)\{[^}]+\}"),
    "part_number": re.compile(r"_part_(\d+)\.json$"),
    "spaced_letters": re.compile(r"\b(?:[a-zA-Z]\s+){2,}[a-zA-Z]\b"),
    "latex_comment": re.compile(r"(?<!\\)%.*$"),
    "latex_cite": re.compile(r"\\cite[a-zA-Z*]*\{[^}]*\}"),
    "bracket_cite": re.compile(r"\[(?:\s*\d+\s*(?:,\s*\d+\s*)*)\]"),
    "latex_ref": re.compile(
        r"\\(?:eqref|ref|label|thlabel|autoref|cref|Cref|pageref|vref)\{[^}]*\}"
    ),
    "leading_label": re.compile(
        r"^\s*(?:definition|notation|algorithm|example|remark|assumption|observation|"
        r"lemma|proposition|theorem|corollary|conjecture|claim|problem|exercise"
        r")\s+\d+(?:\.\d+)*(?:\s*\([^)]*\))?\.?\s*",
        re.IGNORECASE,
    ),
    "generic_cmd": re.compile(r"\\([a-zA-Z]+)\*?"),
}


def replace_latex_command(match: re.Match[str]) -> str:
    token = LATEX_COMMAND_TOKEN_MAP.get(match.group(1), "")
    return f" {token} " if token else " "


def join_spaced_letters(match: re.Match[str]) -> str:
    return match.group(0).replace(" ", "")


def strip_comments_and_labels(text: str) -> str:
    text = "\n".join(RE["latex_comment"].sub(" ", line) for line in text.splitlines())
    return RE["leading_label"].sub("", text)


def strip_citations_and_refs(text: str) -> str:
    for key in ("latex_cite", "bracket_cite", "latex_ref"):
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
        ("\\left", " "),
        ("\\right", " "),
    ]:
        text = text.replace(old, new)
    text = RE["begin_end"].sub(" ", text)
    return text


def normalize_operators(text: str) -> str:
    return (
        text.replace(">=", " ge ")
        .replace("=>", " implies ")
        .replace("<=", " le ")
        .replace("=<", " le ")
    )


def unwrap_format_commands(text: str) -> str:
    prev = None
    while prev != text:
        prev = text
        text = RE["format_cmd"].sub(r" \1 ", text)
    return text


def strip_remaining_latex(text: str) -> str:
    text = RE["generic_cmd"].sub(replace_latex_command, text)
    text = re.sub(r"\\[,;:!]", " ", text)
    text = re.sub(r"\\.", " ", text)
    text = text.replace("_", " ").replace("{", " ").replace("}", " ")
    return text


def normalize_statement_text(text: Any) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    normalized = strip_comments_and_labels(normalized)
    normalized = strip_citations_and_refs(normalized)
    normalized = normalized.lower().replace("\n", " ")
    normalized = normalize_operators(normalized)
    normalized = strip_latex_delimiters(normalized)
    normalized = unwrap_format_commands(normalized)
    normalized = strip_remaining_latex(normalized)
    normalized = RE["spaced_letters"].sub(join_spaced_letters, normalized)
    normalized = re.sub(r"[^a-z0-9_]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized
