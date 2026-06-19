"""Retrieval-specific normalization for RAG keyword search."""

from __future__ import annotations

from collections.abc import Mapping
import re
import unicodedata

from doc_processing.latex_utils.syntax.text import (
    LATEX_COMMAND_TOKEN_MAP,
    RE as LATEX_TEXT_RE,
    join_spaced_letters,
    strip_latex_comments,
    unwrap_format_commands,
)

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
        "\u00d7": " x ",
        "\u00f7": " / ",
        "\u2264": " le ",
        "\u2265": " ge ",
        "\u2260": " ne ",
        "\u221e": " infty ",
        "\u2211": " sum ",
        "\u220f": " prod ",
        "\u222b": " int ",
        "\u221a": " sqrt ",
        "\u2248": " approx ",
        "\u221d": " prop ",
        "\u2192": " to ",
        "\u2190": " from ",
        "\u2194": " iff ",
        "\u21d2": " implies ",
        "\u21d4": " iff ",
        "\u2208": " in ",
        "\u2209": " notin ",
        "\u2282": " subset ",
        "\u2286": " subseteq ",
        "\u2283": " supset ",
        "\u2287": " supseteq ",
        "\u2229": " cap ",
        "\u222a": " cup ",
        "\u2200": " forall ",
        "\u2203": " exists ",
        "\u2205": " emptyset ",
        "\u2115": " n natural naturals natural_numbers ",
        "\u211a": " q rational rationals rational_numbers ",
        "\u211d": " r real reals real_numbers ",
        "\u2124": " z integer integers integer_numbers ",
        "\u2102": " c complex complexes complex_numbers ",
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
        "\u2115": " natural ",
        "\u211a": " rational ",
        "\u211d": " real ",
        "\u2124": " integer ",
        "\u2102": " complex ",
    }
)

_COMMAND_TOKEN_MAP = {
    **LATEX_COMMAND_TOKEN_MAP,
    "neq": "ne",
    "ne": "ne",
    "le": "le",
    "ge": "ge",
    "lt": "lt",
    "gt": "gt",
    "in": "in",
    "notin": "notin",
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
    "times": "x",
    "cdot": "dot",
    "pm": "plusminus",
    "to": "to",
    "mapsto": "to",
    "rightarrow": "to",
    "longrightarrow": "to",
    "leftarrow": "from",
    "longleftarrow": "from",
    "leftrightarrow": "iff",
    "longleftrightarrow": "iff",
    "Rightarrow": "implies",
    "Longrightarrow": "implies",
    "Leftarrow": "impliedby",
    "Longleftarrow": "impliedby",
    "Leftrightarrow": "iff",
    "Longleftrightarrow": "iff",
    "implies": "implies",
    "iff": "iff",
    "land": "and",
    "lor": "or",
    "neg": "not",
}

_MATHBB_EXPANSIONS = {
    "n": "n natural naturals natural_numbers",
    "q": "q rational rationals rational_numbers",
    "r": "r real reals real_numbers",
    "z": "z integer integers integer_numbers",
    "c": "c complex complexes complex_numbers",
}

_QUERY_MATHBB_EXPANSIONS = {
    "n": "natural",
    "q": "rational",
    "r": "real",
    "z": "integer",
    "c": "complex",
}

_SET_CANONICAL_REPLACEMENTS = [
    (re.compile(r"\bnatural(?:\s+numbers?|\s+number|_numbers?|s)\b"), "natural"),
    (re.compile(r"\brational(?:\s+numbers?|\s+number|_numbers?|s)\b"), "rational"),
    (re.compile(r"\breal(?:\s+numbers?|\s+number|_numbers?|s)\b"), "real"),
    (re.compile(r"\binteger(?:\s+numbers?|\s+number|_numbers?|s)\b"), "integer"),
    (re.compile(r"\bcomplex(?:\s+numbers?|\s+number|_numbers?|es)\b"), "complex"),
]

_MATHBB_RE = re.compile(r"\\mathbb\s*\{\s*([A-Za-z])\s*\}")
_REFERENCE_COMMAND_RE = re.compile(
    r"\\(?P<cmd>eqref|ref|label|thlabel|autoref|cref|Cref|pageref|vref|"
    r"cite[a-zA-Z*]*)\s*\{(?P<arg>[^{}]*)\}"
)
_GENERIC_COMMAND_RE = re.compile(r"\\([a-zA-Z]+)\*?")
_MARKDOWN_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_BEGIN_END_RE = re.compile(r"\\(?:begin|end)\{[^}]+\}")
_STRUCTURAL_QUOTE_TRANSLATIONS = str.maketrans(
    {
        "\u201c": '"',
        "\u201d": '"',
    }
)


def normalize_search_text(text: object) -> str:
    """Normalize OCR/LaTeX markdown for keyword indexing."""

    normalized = _normalize_search_value(
        text,
        rendered_char_translations=_RENDERED_CHAR_TRANSLATIONS,
        mathbb_expansions=_MATHBB_EXPANSIONS,
    )
    return _canonicalize_set_terms(normalized)


def normalize_search_query(query: object) -> str:
    """Normalize user retrieval query before FTS / fallback matching."""

    normalized = _normalize_search_value(
        query,
        rendered_char_translations=_QUERY_RENDERED_CHAR_TRANSLATIONS,
        mathbb_expansions=_QUERY_MATHBB_EXPANSIONS,
    )
    return _canonicalize_set_terms(normalized)


def normalize_websearch_query(query: object) -> str:
    """Normalize a query while preserving PostgreSQL websearch operators."""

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
                _append_websearch_term(
                    parts,
                    f'-"{normalized}"' if negated else f'"{normalized}"',
                )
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
            _append_websearch_term(
                parts,
                f"-{normalized}" if negated else normalized,
            )

    if parts and parts[-1] == "OR":
        parts.pop()
    return " ".join(parts)


def _normalize_search_value(
    value: object,
    *,
    rendered_char_translations: Mapping[int, str | int | None],
    mathbb_expansions: dict[str, str],
) -> str:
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
    normalized = _strip_latex_delimiters(normalized)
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


def _canonicalize_set_terms(text: str) -> str:
    normalized = text
    for pattern, replacement in _SET_CANONICAL_REPLACEMENTS:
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
    return _skip_spaces(text, index + 1) < len(text)


def _consume_quoted_phrase(text: str, index: int) -> tuple[str, int]:
    start = index + 1
    end = text.find('"', start)
    if end == -1:
        return text[start:], len(text)
    return text[start:end], end + 1


def _append_websearch_or(parts: list[str]) -> None:
    if parts and parts[-1] != "OR":
        parts.append("OR")


def _append_websearch_term(parts: list[str], term: str) -> None:
    if parts and parts[-1] == "OR":
        parts.append(term)
        return
    parts.append(term)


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
        text.replace("<=>", " iff ")
        .replace("<->", " iff ")
        .replace("=>", " implies ")
        .replace("->", " to ")
        .replace(">=", " ge ")
        .replace("<=", " le ")
        .replace("=<", " le ")
        .replace("!=", " ne ")
    )


def _strip_latex_delimiters(text: str) -> str:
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
    return _BEGIN_END_RE.sub(" ", text)


__all__ = [
    "normalize_search_query",
    "normalize_search_text",
    "normalize_websearch_query",
]
