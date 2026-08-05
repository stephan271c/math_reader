"""Normalize math-heavy text for retrieval keyword fields and queries.

This module owns only lexical normalization. Production BM25 retrieval and the
historical strict-FTS evaluator consume these strings without changing the
citation offsets carried by chunk payloads.
"""

from __future__ import annotations

from collections.abc import Mapping
import re
import unicodedata

from doc_processing.latex_utils.references.commands import (
    supported_reference_command_spellings,
)
from doc_processing.latex_utils.syntax.text import (
    RE as LATEX_TEXT_RE,
    SEMANTIC_LATEX_COMMAND_TOKEN_MAP,
    join_spaced_letters,
    strip_latex_delimiters,
    strip_latex_comments,
    unwrap_format_commands,
)

SEARCH_NORMALIZATION_PROFILE = "math_english_v1"

_RENDERED_CHAR_TRANSLATIONS = str.maketrans(
    {
        "\u00a0": " ",
        "\u00ad": "",
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00b7": " math_dot ",
        "\u00d7": " math_times ",
        "\u00f7": " math_divide ",
        "\u00ac": " logic_not ",
        "\u2192": " math_to ",
        "\u2190": " math_from ",
        "\u2194": " math_iff ",
        "\u21a6": " math_mapsto ",
        "\u21d2": " math_implies ",
        "\u21d4": " math_iff ",
        "\u2208": " math_in ",
        "\u2209": " math_notin ",
        "\u221d": " math_propto ",
        "\u2227": " logic_and ",
        "\u2228": " logic_or ",
        "\u22c5": " math_dot ",
        "\u2264": " le ",
        "\u2265": " ge ",
        "\u2260": " ne ",
        "\u221e": " infty ",
        "\u2211": " sum ",
        "\u220f": " prod ",
        "\u222b": " int ",
        "\u221a": " sqrt ",
        "\u2248": " approx ",
        "\u2282": " subset ",
        "\u2286": " subseteq ",
        "\u2283": " supset ",
        "\u2287": " supseteq ",
        "\u2229": " cap ",
        "\u222a": " cup ",
        "\u2200": " forall ",
        "\u2203": " exists ",
        "\u2205": " emptyset ",
        "\u2115": " n natural set_natural ",
        "\u211a": " q rational set_rational ",
        "\u211d": " r real set_real ",
        "\u2124": " z integer set_integer ",
        "\u2102": " c complex set_complex ",
        "\u03b1": " alpha ",
        "\u03b2": " beta ",
        "\u03b3": " gamma ",
        "\u03b4": " delta ",
        "\u03b5": " epsilon ",
        "\u03b6": " zeta ",
        "\u03b7": " eta ",
        "\u03b8": " theta ",
        "\u03b9": " iota ",
        "\u03ba": " kappa ",
        "\u03bb": " lambda ",
        "\u03bc": " mu ",
        "\u03bd": " nu ",
        "\u03be": " xi ",
        "\u03bf": " omicron ",
        "\u03c0": " pi ",
        "\u03c1": " rho ",
        "\u03c3": " sigma ",
        "\u03c4": " tau ",
        "\u03c5": " upsilon ",
        "\u03c6": " phi ",
        "\u03c7": " chi ",
        "\u03c8": " psi ",
        "\u03c9": " omega ",
        "\u0393": " gamma ",
        "\u0394": " delta ",
        "\u0398": " theta ",
        "\u039b": " lambda ",
        "\u039e": " xi ",
        "\u03a0": " pi ",
        "\u03a3": " sigma ",
        "\u03a6": " phi ",
        "\u03a8": " psi ",
        "\u03a9": " omega ",
    }
)

_SET_SYMBOL_CODEPOINTS = {
    ord("\u2115"),
    ord("\u211a"),
    ord("\u211d"),
    ord("\u2124"),
    ord("\u2102"),
}

_QUERY_RENDERED_CHAR_TRANSLATIONS = str.maketrans(
    {
        **{
            key: value
            for key, value in _RENDERED_CHAR_TRANSLATIONS.items()
            if key not in _SET_SYMBOL_CODEPOINTS
        },
        "\u2115": " set_natural ",
        "\u211a": " set_rational ",
        "\u211d": " set_real ",
        "\u2124": " set_integer ",
        "\u2102": " set_complex ",
    }
)

_COMMAND_TOKEN_MAP = {
    **SEMANTIC_LATEX_COMMAND_TOKEN_MAP,
    "neq": "ne",
    "ne": "ne",
    "le": "le",
    "ge": "ge",
    "lt": "lt",
    "gt": "gt",
    "in": "math_in",
    "notin": "math_notin",
    "subset": "subset",
    "subseteq": "subseteq",
    "supset": "supset",
    "supseteq": "supseteq",
    "cup": "cup",
    "cap": "cap",
    "forall": "forall",
    "exists": "exists",
    "emptyset": "emptyset",
    "sum": "sum",
    "prod": "prod",
    "int": "int",
    "sqrt": "sqrt",
    "approx": "approx",
    "times": "math_times",
    "div": "math_divide",
    "cdot": "math_dot",
    "pm": "plusminus",
    "propto": "math_propto",
    "to": "math_to",
    "mapsto": "math_mapsto",
    "rightarrow": "math_to",
    "longrightarrow": "math_to",
    "leftarrow": "math_from",
    "longleftarrow": "math_from",
    "leftrightarrow": "math_iff",
    "longleftrightarrow": "math_iff",
    "Rightarrow": "math_implies",
    "Longrightarrow": "math_implies",
    "Leftarrow": "math_impliedby",
    "Longleftarrow": "math_impliedby",
    "Leftrightarrow": "math_iff",
    "Longleftrightarrow": "math_iff",
    "implies": "math_implies",
    "iff": "math_iff",
    "land": "logic_and",
    "wedge": "logic_and",
    "lor": "logic_or",
    "vee": "logic_or",
    "neg": "logic_not",
    "lnot": "logic_not",
}

_MATHBB_EXPANSIONS = {
    "n": "n natural set_natural",
    "q": "q rational set_rational",
    "r": "r real set_real",
    "z": "z integer set_integer",
    "c": "c complex set_complex",
}

_QUERY_MATHBB_EXPANSIONS = {
    "n": "set_natural",
    "q": "set_rational",
    "r": "set_real",
    "z": "set_integer",
    "c": "set_complex",
}

_SET_TERM_PATTERNS = [
    (re.compile(r"\bnatural(?:\s+numbers?|\s+number|_numbers?|s)\b"), "natural"),
    (re.compile(r"\brational(?:\s+numbers?|\s+number|_numbers?|s)\b"), "rational"),
    (re.compile(r"\breal(?:\s+numbers?|\s+number|_numbers?|s)\b"), "real"),
    (re.compile(r"\binteger(?:\s+numbers?|\s+number|_numbers?|s)\b"), "integer"),
    (re.compile(r"\bcomplex(?:\s+numbers?|\s+number|_numbers?|es)\b"), "complex"),
]

_MATHBB_RE = re.compile(r"\\mathbb\s*\{\s*([A-Za-z])\s*\}")
# Retrieval retains one-argument command names and payloads as searchable text.
# Citation variants and label declarations use the same syntax but are not live
# reference-mention commands; two-argument ranges intentionally stay generic.
_ONE_ARGUMENT_REFERENCE_SPELLINGS = "|".join(
    re.escape(command)
    for command in sorted(supported_reference_command_spellings(arity=1))
)
_REFERENCE_COMMAND_RE = re.compile(
    rf"\\(?P<cmd>{_ONE_ARGUMENT_REFERENCE_SPELLINGS}|label|thlabel|"
    r"cite[a-zA-Z*]*)\s*\{(?P<arg>[^{}]*)\}"
)
_GENERIC_COMMAND_RE = re.compile(r"\\([a-zA-Z]+)\*?")
_MARKDOWN_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_STRUCTURAL_QUOTE_TRANSLATIONS = str.maketrans(
    {
        "\u201c": '"',
        "\u201d": '"',
    }
)


def normalize_search_text(text: object) -> str:
    """Normalize OCR/LaTeX markdown before storing chunk keyword text."""

    normalized = _normalize_search_value(
        text,
        rendered_char_translations=_RENDERED_CHAR_TRANSLATIONS,
        mathbb_expansions=_MATHBB_EXPANSIONS,
    )
    return _canonicalize_set_terms(normalized, include_plain_alias=True)


def normalize_search_query(query: object) -> str:
    """Normalize user query text into the established math lexeme vocabulary."""

    normalized = _normalize_search_value(
        query,
        rendered_char_translations=_QUERY_RENDERED_CHAR_TRANSLATIONS,
        mathbb_expansions=_QUERY_MATHBB_EXPANSIONS,
    )
    return _canonicalize_set_terms(normalized, include_plain_alias=False)


def normalize_bm25_query(query: object) -> str:
    """Normalize a production query into optional plain BM25 terms.

    Quotes, standalone ``OR``, and unary negation delimit terms instead of
    retaining the structured semantics understood by ``websearch_to_tsquery``.
    pg_textsearch BM25 therefore receives only the shared prose/math lexemes.
    """

    text = str(query or "").translate(_STRUCTURAL_QUOTE_TRANSLATIONS)
    text = re.sub(r"(?<![A-Za-z0-9_])or(?![A-Za-z0-9_])", " ", text, flags=re.I)
    return normalize_search_query(text)


def normalize_websearch_query(query: object) -> str:
    """Normalize text while preserving PostgreSQL websearch operators."""

    text = str(query or "").translate(_STRUCTURAL_QUOTE_TRANSLATIONS)
    parts: list[str] = []
    index = 0
    while index < len(text):
        index = _skip_spaces(text, index)
        if index >= len(text):
            break

        if _is_standalone_or(text, index):
            _append_websearch_or(parts)
            index += 2
            continue

        negated = False
        if _is_negation_start(text, index):
            negated = True
            index = _skip_spaces(text, index + 1)

        if index < len(text) and text[index] == '"':
            phrase, index = _consume_quoted_phrase(text, index)
            normalized = normalize_search_query(phrase)
            if normalized:
                parts.append(f'-"{normalized}"' if negated else f'"{normalized}"')
            continue

        start = index
        while index < len(text):
            if text[index] == '"':
                break
            if _is_standalone_or(text, index):
                break
            if _is_negation_start(text, index):
                break
            index += 1
        normalized = normalize_search_query(text[start:index])
        if normalized:
            parts.append(f"-{normalized}" if negated else normalized)

    if parts and parts[-1] == "OR":
        parts.pop()
    return " ".join(parts)


def _normalize_search_value(
    value: object,
    *,
    rendered_char_translations: Mapping[int, str | int | None],
    mathbb_expansions: dict[str, str],
) -> str:
    """Collapse rendered math and LaTeX commands into comparable tokens."""

    normalized = str(value or "").translate(rendered_char_translations)
    normalized = unicodedata.normalize("NFKC", normalized)
    normalized = normalized.translate(rendered_char_translations)
    normalized = strip_latex_comments(normalized)
    normalized = _MARKDOWN_IMAGE_RE.sub(r" \1 ", normalized)
    normalized = _MARKDOWN_LINK_RE.sub(r" \1 ", normalized)
    normalized = _REFERENCE_COMMAND_RE.sub(_replace_reference_command, normalized)
    normalized = _MATHBB_RE.sub(
        lambda match: _replace_mathbb(match, mathbb_expansions),
        normalized,
    )
    normalized = _normalize_literal_operators(normalized)
    normalized = strip_latex_delimiters(normalized)
    normalized = unwrap_format_commands(normalized)
    normalized = _GENERIC_COMMAND_RE.sub(_replace_latex_command, normalized)
    normalized = re.sub(r"\\[,;:!]", " ", normalized)
    normalized = re.sub(r"\\.", " ", normalized)
    normalized = normalized.replace("\r", "\n").replace("-\n", "")
    normalized = normalized.replace("\n", " ").lower()
    normalized = LATEX_TEXT_RE["spaced_letters"].sub(join_spaced_letters, normalized)
    normalized = re.sub(r"[^a-z0-9_]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _canonicalize_set_terms(text: str, *, include_plain_alias: bool) -> str:
    normalized = text
    for pattern, plain_term in _SET_TERM_PATTERNS:
        replacement = (
            f"{plain_term} set_{plain_term}"
            if include_plain_alias
            else f"set_{plain_term}"
        )
        normalized = pattern.sub(replacement, normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _skip_spaces(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def _is_standalone_or(text: str, index: int) -> bool:
    if text[index : index + 2].lower() != "or":
        return False
    before = text[index - 1] if index > 0 else " "
    after = text[index + 2] if index + 2 < len(text) else " "
    return not (before.isalnum() or before == "_") and not (
        after.isalnum() or after == "_"
    )


def _is_negation_start(text: str, index: int) -> bool:
    if text[index] != "-":
        return False
    before = text[index - 1] if index > 0 else " "
    if before and not before.isspace():
        return False
    return index + 1 < len(text) and not text[index + 1].isspace()


def _consume_quoted_phrase(text: str, index: int) -> tuple[str, int]:
    start = index + 1
    end = text.find('"', start)
    if end == -1:
        return text[start:], len(text)
    return text[start:end], end + 1


def _append_websearch_or(parts: list[str]) -> None:
    if parts and parts[-1] != "OR":
        parts.append("OR")


def _replace_reference_command(match: re.Match[str]) -> str:
    command = match.group("cmd").lower()
    if command.startswith("cite"):
        command = "cite"
    args = _argument_tokens(match.group("arg"))
    return f" {command} {args} "


def _argument_tokens(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    normalized = normalized.translate(_RENDERED_CHAR_TRANSLATIONS)
    normalized = re.sub(r"[^A-Za-z0-9_]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip().lower()


def _replace_mathbb(
    match: re.Match[str],
    expansions: dict[str, str],
) -> str:
    value = match.group(1).lower()
    return f" {expansions.get(value, value)} "


def _replace_latex_command(match: re.Match[str]) -> str:
    command = match.group(1)
    token = _COMMAND_TOKEN_MAP.get(command) or _COMMAND_TOKEN_MAP.get(command.lower())
    return f" {token} " if token else " "


def _normalize_literal_operators(text: str) -> str:
    return (
        text.replace("<=>", " math_iff ")
        .replace("<->", " math_iff ")
        .replace("=>", " math_implies ")
        .replace("->", " math_to ")
        .replace(">=", " ge ")
        .replace("<=", " le ")
        .replace("=<", " le ")
        .replace("!=", " ne ")
        .replace(">", " gt ")
        .replace("<", " lt ")
    )


__all__ = [
    "SEARCH_NORMALIZATION_PROFILE",
    "normalize_bm25_query",
    "normalize_search_query",
    "normalize_search_text",
    "normalize_websearch_query",
]
