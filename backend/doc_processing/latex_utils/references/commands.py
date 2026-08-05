"""Shared LaTeX command recognition for labels, references, and citations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

LABEL_RE = re.compile(r"\\label\s*\{([^}]*)\}")
BIBITEM_RE = re.compile(r"\\bibitem\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")
REF_COMMAND_RE = re.compile(
    r"\\(?P<cmd>eqref|ref|cref|Cref|autoref|vref|Vref|pageref|cpageref|nameref)"
    r"(?P<star>\*)?"
    r"\s*\{(?P<labels>[^}]*)\}"
)
REF_RANGE_COMMAND_RE = re.compile(
    r"\\(?P<cmd>crefrange|Crefrange)(?P<star>\*)?"
    r"\s*\{(?P<first>[^{}]*)\}\s*\{(?P<last>[^{}]*)\}"
)
UNSUPPORTED_REF_WRAPPER_RE = re.compile(
    r"\\(?P<cmd>hyperref|hyperlink)"
    r"\s*\[(?P<label>[^\]]*)\]\s*\{(?P<body>[^{}]*)\}"
)
CITE_COMMAND_RE = re.compile(
    r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)?(?:\[[^\]]*\]\s*)?\{(?P<keys>[^}]*)\}"
)


ReferenceCommandKind = Literal["label", "range", "wrapper"]
_REFERENCE_COMMAND_ARITY = {
    "eqref": 1,
    "ref": 1,
    "cref": 1,
    "Cref": 1,
    "autoref": 1,
    "vref": 1,
    "Vref": 1,
    "pageref": 1,
    "cpageref": 1,
    "nameref": 1,
    "crefrange": 2,
    "Crefrange": 2,
}
_REFERENCE_WRAPPER_ARGUMENTS = {
    "hyperref": (("[", "]"), ("{", "}")),
    "hyperlink": (("{", "}"), ("{", "}")),
}
_MAX_REFERENCE_COMMAND_SPAN = 4096


@dataclass(frozen=True, slots=True)
class ReferenceCommandSpan:
    """One bounded reference-like command span with balanced arguments."""

    command: str
    kind: ReferenceCommandKind
    arguments: tuple[str, ...]
    start: int
    end: int
    starred: bool = False
    complete: bool = True


def _balanced_argument(
    text: str,
    *,
    start: int,
    opening: str,
    closing: str,
    limit: int,
) -> tuple[str, int, bool] | None:
    if start >= limit or text[start] != opening:
        return None
    depth = 1
    cursor = start + 1
    while cursor < limit:
        char = text[cursor]
        if char == "\\" and cursor + 1 < limit:
            cursor += 2
            continue
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return text[start + 1 : cursor], cursor + 1, True
        cursor += 1
    return text[start + 1 : limit], limit, False


def scan_reference_commands(text: str) -> tuple[ReferenceCommandSpan, ...]:
    """Scan supported reference commands and known wrappers without expansion.

    Balanced argument scanning preserves the complete source span for nested
    dynamic labels. A malformed or excessively long command is retained only
    through the bounded scan limit and marked incomplete so callers can abstain.
    """

    spans: list[ReferenceCommandSpan] = []
    cursor = 0
    while cursor < len(text):
        command_start = text.find("\\", cursor)
        if command_start < 0:
            break
        name_end = command_start + 1
        while name_end < len(text) and text[name_end].isalpha():
            name_end += 1
        command = text[command_start + 1 : name_end]
        arity = _REFERENCE_COMMAND_ARITY.get(command)
        wrapper_arguments = _REFERENCE_WRAPPER_ARGUMENTS.get(command)
        if arity is None and wrapper_arguments is None:
            cursor = command_start + 1
            continue

        position = name_end
        starred = position < len(text) and text[position] == "*"
        if starred:
            position += 1
        while position < len(text) and text[position].isspace():
            position += 1
        limit = min(len(text), command_start + _MAX_REFERENCE_COMMAND_SPAN)
        delimiters = (("{", "}"),) * arity if arity is not None else wrapper_arguments
        assert delimiters is not None
        arguments: list[str] = []
        complete = True
        for argument_index, (opening, closing) in enumerate(delimiters):
            parsed = _balanced_argument(
                text,
                start=position,
                opening=opening,
                closing=closing,
                limit=limit,
            )
            if parsed is None:
                complete = False
                break
            argument, position, argument_complete = parsed
            arguments.append(argument)
            if not argument_complete:
                complete = False
                break
            if argument_index + 1 < len(delimiters):
                while position < limit and text[position].isspace():
                    position += 1
        if not arguments:
            cursor = command_start + 1
            continue

        kind: ReferenceCommandKind
        if wrapper_arguments is not None:
            kind = "wrapper"
        elif arity == 2:
            kind = "range"
        else:
            kind = "label"
        spans.append(
            ReferenceCommandSpan(
                command=command,
                kind=kind,
                arguments=tuple(arguments),
                start=command_start,
                end=position,
                starred=starred,
                complete=complete and len(arguments) == len(delimiters),
            )
        )
        cursor = max(position, command_start + 1)
    return tuple(spans)


__all__ = [
    "BIBITEM_RE",
    "CITE_COMMAND_RE",
    "LABEL_RE",
    "REF_COMMAND_RE",
    "REF_RANGE_COMMAND_RE",
    "ReferenceCommandSpan",
    "UNSUPPORTED_REF_WRAPPER_RE",
    "scan_reference_commands",
]
