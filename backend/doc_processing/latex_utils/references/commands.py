"""Shared LaTeX command recognition for labels, references, and citations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from doc_processing.latex_utils.syntax.comments import CommentIndex

LABEL_RE = re.compile(r"\\label\s*\{([^}]*)\}")
BIBITEM_RE = re.compile(r"\\bibitem\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")
CITE_COMMAND_RE = re.compile(
    r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)?(?:\[[^\]]*\]\s*)?\{(?P<keys>[^}]*)\}"
)


ReferenceCommandKind = Literal["label", "range", "wrapper"]
ReferenceCommandReason = Literal[
    "missing_argument",
    "unclosed_argument",
    "span_limit",
    "unsupported_wrapper",
]
_REFERENCE_COMMAND_SPECS = {
    "eqref": ("eqref", 1),
    "ref": ("ref", 1),
    "cref": ("cref", 1),
    "Cref": ("cref", 1),
    "autoref": ("autoref", 1),
    "vref": ("vref", 1),
    "Vref": ("vref", 1),
    "pageref": ("pageref", 1),
    "cpageref": ("cpageref", 1),
    "nameref": ("nameref", 1),
    "crefrange": ("crefrange", 2),
    "Crefrange": ("crefrange", 2),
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
    arity: int
    kind: ReferenceCommandKind
    arguments: tuple[str, ...]
    argument_spans: tuple[tuple[int, int], ...]
    start: int
    end: int
    starred: bool = False
    complete: bool = True
    reason: ReferenceCommandReason | None = None


def _balanced_argument(
    text: str,
    *,
    start: int,
    opening: str,
    closing: str,
    limit: int,
    comments: CommentIndex,
) -> tuple[str, tuple[int, int], int, ReferenceCommandReason | None] | None:
    if start >= limit or text[start] != opening:
        return None
    depth = 1
    cursor = start + 1
    while cursor < limit:
        if comments.contains(cursor):
            cursor += 1
            continue
        char = text[cursor]
        if char == "\\" and cursor + 1 < limit:
            cursor += 2
            continue
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return (
                    _semantic_argument(text, start + 1, cursor, comments),
                    (start + 1, cursor),
                    cursor + 1,
                    None,
                )
        cursor += 1
    reason: ReferenceCommandReason = (
        "span_limit" if limit < len(text) else "unclosed_argument"
    )
    return (
        _semantic_argument(text, start + 1, limit, comments),
        (start + 1, limit),
        limit,
        reason,
    )


def _semantic_argument(text: str, start: int, end: int, comments: CommentIndex) -> str:
    """Remove active TeX comments while leaving the raw argument span intact."""

    parts: list[str] = []
    cursor = start
    while cursor < end:
        if text[cursor] == "%" and comments.contains(cursor + 1):
            cursor += 1
            while cursor < end and comments.contains(cursor):
                cursor += 1
            continue
        if not comments.contains(cursor):
            parts.append(text[cursor])
        cursor += 1
    return "".join(parts)


def _is_escaped_start(text: str, pos: int) -> bool:
    backslashes = 0
    scan = pos - 1
    while scan >= 0 and text[scan] == "\\":
        backslashes += 1
        scan -= 1
    return backslashes % 2 == 1


def _skip_tex_space_and_comments(
    text: str, pos: int, limit: int, comments: CommentIndex
) -> int:
    while pos < limit:
        if text[pos].isspace():
            pos += 1
            continue
        if text[pos] != "%" or not comments.contains(pos + 1):
            break
        pos += 1
        while pos < limit and comments.contains(pos):
            pos += 1
    return pos


def supported_reference_commands() -> frozenset[str]:
    """Return normalized supported command names from the canonical registry."""

    return frozenset(spec[0] for spec in _REFERENCE_COMMAND_SPECS.values())


def scan_reference_commands(text: str) -> tuple[ReferenceCommandSpan, ...]:
    """Scan supported reference commands and known wrappers without expansion.

    Balanced argument scanning preserves the complete source span for nested
    dynamic labels. A malformed or excessively long command is retained only
    through the bounded scan limit and marked incomplete so callers can abstain.
    """

    spans: list[ReferenceCommandSpan] = []
    comments = CommentIndex.from_text(text)
    cursor = 0
    while cursor < len(text):
        command_start = text.find("\\", cursor)
        if command_start < 0:
            break
        if comments.contains(command_start) or _is_escaped_start(text, command_start):
            cursor = command_start + 1
            continue
        name_end = command_start + 1
        while name_end < len(text) and text[name_end].isalpha():
            name_end += 1
        source_command = text[command_start + 1 : name_end]
        spec = _REFERENCE_COMMAND_SPECS.get(source_command)
        wrapper_arguments = _REFERENCE_WRAPPER_ARGUMENTS.get(source_command)
        if spec is None and wrapper_arguments is None:
            cursor = command_start + 1
            continue

        command, arity = spec if spec is not None else (source_command.lower(), 2)

        position = name_end
        starred = position < len(text) and text[position] == "*"
        if starred:
            position += 1
        limit = min(len(text), command_start + _MAX_REFERENCE_COMMAND_SPAN)
        position = _skip_tex_space_and_comments(text, position, limit, comments)
        delimiters = (("{", "}"),) * arity if spec is not None else wrapper_arguments
        assert delimiters is not None
        arguments: list[str] = []
        argument_spans: list[tuple[int, int]] = []
        reason: ReferenceCommandReason | None = None
        for argument_index, (opening, closing) in enumerate(delimiters):
            parsed = _balanced_argument(
                text,
                start=position,
                opening=opening,
                closing=closing,
                limit=limit,
                comments=comments,
            )
            if parsed is None:
                reason = "missing_argument"
                break
            argument, argument_span, position, argument_reason = parsed
            arguments.append(argument)
            argument_spans.append(argument_span)
            if argument_reason is not None:
                reason = argument_reason
                break
            if argument_index + 1 < len(delimiters):
                position = _skip_tex_space_and_comments(text, position, limit, comments)
        kind: ReferenceCommandKind
        if wrapper_arguments is not None:
            kind = "wrapper"
            reason = reason or "unsupported_wrapper"
        elif arity == 2:
            kind = "range"
        else:
            kind = "label"
        spans.append(
            ReferenceCommandSpan(
                command=command,
                arity=len(delimiters),
                kind=kind,
                arguments=tuple(arguments),
                argument_spans=tuple(argument_spans),
                start=command_start,
                end=position,
                starred=starred,
                complete=reason is None and len(arguments) == len(delimiters),
                reason=reason,
            )
        )
        cursor = max(position, command_start + 1)
    return tuple(spans)


__all__ = [
    "BIBITEM_RE",
    "CITE_COMMAND_RE",
    "LABEL_RE",
    "ReferenceCommandSpan",
    "scan_reference_commands",
    "supported_reference_commands",
]
