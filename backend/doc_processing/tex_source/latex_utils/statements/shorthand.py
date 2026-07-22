r"""Normalize legacy shorthand theorem endings when they behave structurally.

Commands such as ``\et`` are rewritten only outside definitions and math. If a
document defines the command before use, the definition must look like the
expected environment end before normalization proceeds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..syntax.comments import is_position_commented

from ..syntax.definitions import LatexDefinition, collect_latex_definitions
from ..syntax.math_spans import collect_latex_math_spans
from ..syntax.spans import is_position_in_spans, merge_spans

END_COMMAND_TO_ENV = {
    "et": "theorem",
    "el": "lemma",
    "ep": "proposition",
    "ec": "corollary",
    "ed": "definition",
}


@dataclass(frozen=True)
class ShorthandCommandUse:
    """Source slice for a candidate legacy environment-ending command."""

    start: int
    end: int
    command: str


def _shorthand_command_pattern() -> re.Pattern[str]:
    command_pattern = "|".join(re.escape(command) for command in END_COMMAND_TO_ENV)
    return re.compile(rf"\\(?P<command>{command_pattern})\b")


def _collect_shorthand_uses(tex_content: str) -> list[ShorthandCommandUse]:
    uses: list[ShorthandCommandUse] = []
    for match in _shorthand_command_pattern().finditer(tex_content):
        if is_position_commented(tex_content, match.start()):
            continue
        uses.append(
            ShorthandCommandUse(
                start=match.start(),
                end=match.end(),
                command=match.group("command"),
            )
        )
    return uses


def _body_defines_env_end(body: str, env_name: str) -> bool:
    return (
        re.search(rf"\\end\s*\{{\s*{re.escape(env_name)}\s*\}}", body, re.IGNORECASE)
        is not None
    )


def _active_definition_for_use(
    definitions: list[LatexDefinition], command: str, pos: int
) -> LatexDefinition | None:
    for definition in reversed(definitions):
        if definition.end <= pos and definition.macro_name == command:
            return definition
    return None


def _should_normalize_shorthand_use(
    use: ShorthandCommandUse, definitions: list[LatexDefinition]
) -> bool:
    active_definition = _active_definition_for_use(definitions, use.command, use.start)
    if active_definition is None:
        return True
    expected_env_name = END_COMMAND_TO_ENV[use.command]
    return active_definition.body is not None and _body_defines_env_end(
        active_definition.body, expected_env_name
    )


def shorthand_env_end_replacements(
    tex_content: str,
) -> list[tuple[int, int, str]]:
    """Return validated shorthand replacements in raw-source coordinates."""
    definitions = collect_latex_definitions(tex_content)
    definition_spans = merge_spans(
        [(definition.start, definition.end) for definition in definitions]
    )
    blocked_spans = merge_spans(
        definition_spans + collect_latex_math_spans(tex_content)
    )

    replacements: list[tuple[int, int, str]] = []
    for use in _collect_shorthand_uses(tex_content):
        if is_position_in_spans(blocked_spans, use.start):
            continue
        if not _should_normalize_shorthand_use(use, definitions):
            continue
        replacements.append(
            (use.start, use.end, rf"\end{{{END_COMMAND_TO_ENV[use.command]}}}")
        )

    return replacements


def normalize_shorthand_env_endings(tex_content: str) -> str:
    """Rewrite recognized shorthand endings without changing unrelated TeX."""
    replacements = shorthand_env_end_replacements(tex_content)
    if not replacements:
        return tex_content

    parts: list[str] = []
    cursor = 0
    for start, end, replacement in replacements:
        parts.append(tex_content[cursor:start])
        parts.append(replacement)
        cursor = end
    parts.append(tex_content[cursor:])
    return "".join(parts)


__all__ = [
    "END_COMMAND_TO_ENV",
    "ShorthandCommandUse",
    "normalize_shorthand_env_endings",
    "shorthand_env_end_replacements",
]
