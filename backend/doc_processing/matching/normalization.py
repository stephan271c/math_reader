"""Versioned, task-specific normalization profiles for matching.

The profiles share rendered-character and LaTeX command mechanics, but they do
not imply one universal matching policy.  Their token streams preserve raw
zero-based half-open spans and make lossy structural cleanup observable.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import ClassVar

from doc_processing.latex_utils.references.commands import supported_reference_commands
from doc_processing.latex_utils.statements.normalization import (
    LOSSY_LATEX_COMMAND_FAMILIES,
)
from doc_processing.latex_utils.syntax.rendered import (
    RENDERED_CHARACTER_EQUIVALENTS,
)
from doc_processing.latex_utils.syntax.text import (
    SEMANTIC_LATEX_COMMAND_TOKEN_MAP,
)
from doc_processing.matching.tokens import NormalizedToken

RENDERED_ALIGNMENT_PROFILE_ID = "rendered-alignment-tokens-v1"
STATEMENT_OFFSET_PROFILE_ID = "statement-offset-tokens-v1"

_COMMAND_RE = re.compile(r"\\([A-Za-z]+)(\*)?")
_BRACKETED_NUMERALS_RE = re.compile(r"\[(?:\s*\d+\s*(?:,\s*\d+\s*)*)\]")
_ASCII_OPERATOR_REPLACEMENTS = (
    ("<=>", "iff"),
    ("<->", "iff"),
    ("=>", "implies"),
    ("->", "to"),
    ("!=", "ne"),
    (">=", "ge"),
    ("<=", "le"),
    ("=<", "le"),
)
_CASE_SENSITIVE_COMMANDS = {
    "Longleftrightarrow": "iff",
    "Leftrightarrow": "iff",
    "Longrightarrow": "implies",
    "Rightarrow": "implies",
    "Longleftarrow": "impliedby",
    "Leftarrow": "impliedby",
}
# These normalizers consume exactly one braced argument. Citation and label
# commands share that syntax but are not live reference-mention commands.
_REFERENCE_COMMANDS = supported_reference_commands(arity=1) | frozenset(
    {"cite", "label", "thlabel"}
)
_NEUTRAL_COMMAND_ARGUMENTS = frozenset({"begin", "end"})
_SUPERSCRIPT_REPLACEMENTS = {
    value: unicodedata.normalize("NFKC", value) for value in "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ"
}
_SUBSCRIPT_REPLACEMENTS = {
    value: unicodedata.normalize("NFKC", value)
    for value in "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ"
}


class _TokenBuilder:
    def __init__(self) -> None:
        self.tokens: list[NormalizedToken] = []
        self._parts: list[str] = []
        self._start: int | None = None
        self._end: int | None = None

    def append(self, value: str, raw_start: int, raw_end: int) -> None:
        if not value:
            return
        if self._start is None:
            self._start = raw_start
        self._end = raw_end
        self._parts.append(value.lower())

    def boundary(self) -> None:
        if not self._parts or self._start is None or self._end is None:
            self._parts.clear()
            self._start = None
            self._end = None
            return
        value = "".join(self._parts)
        self.tokens.append(
            NormalizedToken(
                value=value,
                raw_start=self._start,
                raw_end=self._end,
            )
        )
        self._parts = []
        self._start = None
        self._end = None

    def token(self, value: str, raw_start: int, raw_end: int) -> None:
        self.boundary()
        normalized = value.lower()
        self.tokens.append(
            NormalizedToken(
                value=normalized,
                raw_start=raw_start,
                raw_end=raw_end,
            )
        )


@dataclass(frozen=True, slots=True)
class _ScannedTokens:
    tokens: tuple[NormalizedToken, ...]
    warnings: tuple[str, ...]


def _is_escaped(text: str, index: int) -> bool:
    backslashes = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        backslashes += 1
        index -= 1
    return backslashes % 2 == 1


def _braced_argument_end(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    if index >= len(text) or text[index] != "{":
        return index
    depth = 0
    for offset in range(index, len(text)):
        if text[offset] == "{" and not _is_escaped(text, offset):
            depth += 1
        elif text[offset] == "}" and not _is_escaped(text, offset):
            depth -= 1
            if depth == 0:
                return offset + 1
    return len(text)


def _emit_replacement(
    builder: _TokenBuilder,
    replacement: str,
    raw_start: int,
    raw_end: int,
) -> None:
    pieces = re.findall(r"[A-Za-z0-9]+", replacement)
    for piece in pieces:
        builder.token(piece, raw_start, raw_end)


def _join_spaced_letters(
    text: str,
    tokens: list[NormalizedToken],
) -> tuple[NormalizedToken, ...]:
    result: list[NormalizedToken] = []
    index = 0
    while index < len(tokens):
        end = index + 1
        first = tokens[index]
        if len(first.value) == 1 and first.value.isascii() and first.value.isalpha():
            while end < len(tokens):
                previous = tokens[end - 1]
                current = tokens[end]
                if not (
                    len(current.value) == 1
                    and current.value.isascii()
                    and current.value.isalpha()
                    and text[previous.raw_end : current.raw_start].isspace()
                ):
                    break
                end += 1
        if end - index >= 3:
            group = tokens[index:end]
            result.append(
                NormalizedToken(
                    value="".join(item.value for item in group),
                    raw_start=group[0].raw_start,
                    raw_end=group[-1].raw_end,
                )
            )
            index = end
        else:
            result.append(first)
            index += 1
    return tuple(result)


def _scan_profile_tokens(
    text: str,
    *,
    preserve_reference_content: bool,
    preserve_structure_tokens: bool,
) -> _ScannedTokens:
    builder = _TokenBuilder()
    warnings: set[str] = set()
    index = 0
    while index < len(text):
        char = text[index]

        if char == "%" and not _is_escaped(text, index):
            builder.boundary()
            newline = text.find("\n", index)
            index = len(text) if newline < 0 else newline
            continue

        if (
            char == "-"
            and index > 0
            and text[index - 1].isalnum()
            and index + 1 < len(text)
            and text[index + 1] in "\r\n"
        ):
            newline_end = index + 1
            if text[newline_end : newline_end + 2] == "\r\n":
                newline_end += 2
            else:
                newline_end += 1
            if newline_end < len(text) and text[newline_end].isalnum():
                index = newline_end
                continue

        if char.isspace():
            builder.boundary()
            index += 1
            continue

        if char == "\\":
            command_match = _COMMAND_RE.match(text, index)
            if command_match is None:
                builder.boundary()
                index += min(2, len(text) - index)
                continue
            command = command_match.group(1)
            command_end = command_match.end()
            command_key = command.lower()
            if command in _CASE_SENSITIVE_COMMANDS:
                builder.token(_CASE_SENSITIVE_COMMANDS[command], index, command_end)
            elif command_key in SEMANTIC_LATEX_COMMAND_TOKEN_MAP:
                builder.token(
                    SEMANTIC_LATEX_COMMAND_TOKEN_MAP[command_key],
                    index,
                    command_end,
                )
            elif command_key in LOSSY_LATEX_COMMAND_FAMILIES:
                family = LOSSY_LATEX_COMMAND_FAMILIES[command_key]
                warnings.add(f"lossy_structure:{family}")
                if preserve_structure_tokens and family in {"fraction", "binomial"}:
                    builder.token(family, index, command_end)
            elif command_key in _REFERENCE_COMMANDS:
                if not preserve_reference_content:
                    command_end = _braced_argument_end(text, command_end)
            elif command_key in _NEUTRAL_COMMAND_ARGUMENTS:
                command_end = _braced_argument_end(text, command_end)
            elif command_key not in {
                "big",
                "bigg",
                "bigl",
                "bigr",
                "boldsymbol",
                "displaystyle",
                "emph",
                "left",
                "limits",
                "mathbb",
                "mathcal",
                "mathbf",
                "mathit",
                "mathrm",
                "mathsf",
                "mathtt",
                "nolimits",
                "operatorname",
                "quad",
                "qquad",
                "right",
                "scriptstyle",
                "scriptscriptstyle",
                "text",
                "textstyle",
                "textrm",
            }:
                warnings.add(f"unknown_command:{command}")
            builder.boundary()
            index = command_end
            continue

        if not preserve_reference_content and char == "[":
            bracketed = _BRACKETED_NUMERALS_RE.match(text, index)
            if bracketed is not None:
                builder.boundary()
                index = bracketed.end()
                continue

        matched_operator = False
        for surface, replacement in _ASCII_OPERATOR_REPLACEMENTS:
            if text.startswith(surface, index):
                builder.token(replacement, index, index + len(surface))
                index += len(surface)
                matched_operator = True
                break
        if matched_operator:
            continue

        if char in _SUPERSCRIPT_REPLACEMENTS:
            builder.token("sup", index, index + 1)
            _emit_replacement(
                builder,
                _SUPERSCRIPT_REPLACEMENTS[char],
                index,
                index + 1,
            )
            index += 1
            continue
        if char in _SUBSCRIPT_REPLACEMENTS:
            builder.token("sub", index, index + 1)
            _emit_replacement(
                builder,
                _SUBSCRIPT_REPLACEMENTS[char],
                index,
                index + 1,
            )
            index += 1
            continue

        replacement = RENDERED_CHARACTER_EQUIVALENTS.get(char)
        if replacement is not None:
            if replacement:
                if replacement == "-":
                    builder.token("minus", index, index + 1)
                else:
                    _emit_replacement(builder, replacement, index, index + 1)
            index += 1
            continue

        single_operators = {
            "+": "plus",
            "-": "minus",
            "/": "slash",
            "=": "equals",
            ">": "gt",
            "<": "lt",
            "^": "sup",
            "_": "sub",
        }
        if char in single_operators:
            builder.token(single_operators[char], index, index + 1)
            index += 1
            continue

        normalized_char = unicodedata.normalize("NFKC", char)
        if normalized_char.isalnum():
            builder.append(normalized_char, index, index + 1)
        elif any(item.isalnum() for item in normalized_char):
            for item in normalized_char:
                if item.isalnum():
                    builder.append(item, index, index + 1)
                else:
                    builder.boundary()
        else:
            builder.boundary()
        index += 1

    builder.boundary()
    return _ScannedTokens(
        tokens=_join_spaced_letters(text, builder.tokens),
        warnings=tuple(sorted(warnings)),
    )


@dataclass(frozen=True, slots=True)
class RenderedAlignmentTokens:
    """Lossy PDF-rendered/OCR-LaTeX tokens with raw source spans.

    These tokens are candidate-generation evidence.  Structural command loss is
    reported in ``warnings`` and must never be presented as exact mathematical
    identity.
    """

    raw_text: str
    tokens: tuple[NormalizedToken, ...]
    warnings: tuple[str, ...]
    profile_id: ClassVar[str] = RENDERED_ALIGNMENT_PROFILE_ID

    @classmethod
    def from_text(cls, text: str) -> "RenderedAlignmentTokens":
        raw_text = text
        scanned = _scan_profile_tokens(
            raw_text,
            preserve_reference_content=False,
            preserve_structure_tokens=False,
        )
        return cls(raw_text=raw_text, tokens=scanned.tokens, warnings=scanned.warnings)

    @property
    def values(self) -> tuple[str, ...]:
        return tuple(token.value for token in self.tokens)

    @property
    def normalized_text(self) -> str:
        return " ".join(self.values)


@dataclass(frozen=True, slots=True)
class StatementOffsetTokens:
    """Location-oriented LLM/Markdown tokens with discriminating content.

    Visible headings, labels, bracketed numerals, variables, and math structure
    are retained.  The profile does not strip a leading statement name and is
    not an exact statement-identity key.
    """

    raw_text: str
    tokens: tuple[NormalizedToken, ...]
    warnings: tuple[str, ...]
    profile_id: ClassVar[str] = STATEMENT_OFFSET_PROFILE_ID

    @classmethod
    def from_text(cls, text: str) -> "StatementOffsetTokens":
        raw_text = text
        scanned = _scan_profile_tokens(
            raw_text,
            preserve_reference_content=True,
            preserve_structure_tokens=True,
        )
        return cls(raw_text=raw_text, tokens=scanned.tokens, warnings=scanned.warnings)

    @property
    def values(self) -> tuple[str, ...]:
        return tuple(token.value for token in self.tokens)

    @property
    def normalized_text(self) -> str:
        return " ".join(self.values)


__all__ = [
    "RENDERED_ALIGNMENT_PROFILE_ID",
    "STATEMENT_OFFSET_PROFILE_ID",
    "RenderedAlignmentTokens",
    "StatementOffsetTokens",
]
