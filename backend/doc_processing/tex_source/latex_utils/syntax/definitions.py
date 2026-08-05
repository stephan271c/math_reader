"""Scan TeX macro/environment definitions that should not be parsed as content.

Definition spans are used as blocked regions by math and structure discovery.
The parser records only the definition shape needed by later conservative
normalizers; malformed or parameter-heavy definitions stay opaque.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .comments import is_position_commented

from .groups import (
    is_escaped,
    read_command_name,
    read_group,
    skip_whitespace,
    skip_tex_whitespace_and_comments,
)
from .spans import merge_spans


@dataclass(frozen=True)
class LatexDefinition:
    """Definition slice with optional macro body semantics for alias checks."""

    start: int
    end: int
    macro_name: str | None
    body: str | None
    arg_count: int | None = None


_COMMAND_DEFINITION_NAMES = {
    "newcommand",
    "renewcommand",
    "providecommand",
    "DeclareRobustCommand",
}
_ENVIRONMENT_DEFINITION_NAMES = {"newenvironment", "renewenvironment"}
_TEX_DEFINITION_NAMES = {"def", "gdef", "xdef", "edef"}


def _extract_macro_name(raw: str) -> str | None:
    raw = raw.strip()
    command = read_command_name(raw, 0)
    if command is None:
        return None
    return command[0]


def _parse_command_definition(
    text: str, start: int, pos: int
) -> LatexDefinition | None:
    pos = skip_tex_whitespace_and_comments(text, pos)
    if pos < len(text) and text[pos] == "*":
        pos += 1
    pos = skip_tex_whitespace_and_comments(text, pos)

    macro_name: str | None = None
    macro_group = read_group(text, pos, "{", "}")
    if macro_group is not None:
        _, pos, macro_raw = macro_group
        macro_name = _extract_macro_name(macro_raw)
    else:
        command = read_command_name(text, pos)
        if command is None:
            return None
        macro_name, pos = command

    pos = skip_tex_whitespace_and_comments(text, pos)
    arg_count: int | None = 0
    arg_group = read_group(text, pos, "[", "]")
    if arg_group is not None:
        _, pos, arg_raw = arg_group
        arg_raw = arg_raw.strip()
        arg_count = int(arg_raw) if arg_raw.isdigit() else None
        pos = skip_tex_whitespace_and_comments(text, pos)
        default_group = read_group(text, pos, "[", "]")
        if default_group is not None:
            _, pos, _ = default_group

    pos = skip_tex_whitespace_and_comments(text, pos)
    body_group = read_group(text, pos, "{", "}")
    if body_group is None:
        return LatexDefinition(start, pos, macro_name, None, arg_count)
    _, end, body = body_group
    return LatexDefinition(start, end, macro_name, body, arg_count)


def _parse_tex_definition(text: str, start: int, pos: int) -> LatexDefinition | None:
    pos = skip_whitespace(text, pos)
    command = read_command_name(text, pos)
    if command is None:
        return None
    macro_name, pos = command

    param_start = pos
    while pos < len(text):
        if text[pos] == "{" and not is_escaped(text, pos):
            body_group = read_group(text, pos, "{", "}")
            if body_group is None:
                return LatexDefinition(start, pos, macro_name, None, None)
            _, end, body = body_group
            parameter_text = text[param_start:pos]
            arg_count = 0 if "#" not in parameter_text else None
            return LatexDefinition(start, end, macro_name, body, arg_count)
        pos += 1
    return LatexDefinition(start, pos, macro_name, None, None)


def _parse_environment_definition(
    text: str, start: int, pos: int
) -> LatexDefinition | None:
    pos = skip_tex_whitespace_and_comments(text, pos)
    if pos < len(text) and text[pos] == "*":
        pos += 1
    pos = skip_tex_whitespace_and_comments(text, pos)
    name_group = read_group(text, pos, "{", "}")
    if name_group is None:
        return None
    _, pos, _ = name_group
    for _ in range(2):
        pos = skip_tex_whitespace_and_comments(text, pos)
        optional_group = read_group(text, pos, "[", "]")
        if optional_group is None:
            break
        _, pos, _ = optional_group

    pos = skip_tex_whitespace_and_comments(text, pos)
    begin_group = read_group(text, pos, "{", "}")
    if begin_group is None:
        return LatexDefinition(start, pos, None, None)
    _, pos, begin_body = begin_group

    pos = skip_tex_whitespace_and_comments(text, pos)
    end_group = read_group(text, pos, "{", "}")
    if end_group is None:
        return LatexDefinition(start, pos, None, begin_body)
    _, end, end_body = end_group
    return LatexDefinition(start, end, None, f"{begin_body}\n{end_body}")


def collect_latex_definitions(
    tex_content: str,
    *,
    is_commented: Callable[[int], bool] | None = None,
) -> list[LatexDefinition]:
    """Collect recognized definitions outside commented source."""
    definitions: list[LatexDefinition] = []
    pos = 0
    while pos < len(tex_content):
        start = tex_content.find("\\", pos)
        if start < 0:
            break
        if (
            is_commented(start)
            if is_commented is not None
            else is_position_commented(tex_content, start)
        ):
            pos = start + 1
            continue

        command = read_command_name(tex_content, start)
        if command is None:
            pos = start + 1
            continue
        name, command_end = command

        definition: LatexDefinition | None = None
        if name in _COMMAND_DEFINITION_NAMES:
            definition = _parse_command_definition(tex_content, start, command_end)
        elif name in _TEX_DEFINITION_NAMES:
            definition = _parse_tex_definition(tex_content, start, command_end)
        elif name in _ENVIRONMENT_DEFINITION_NAMES:
            definition = _parse_environment_definition(tex_content, start, command_end)

        if definition is None:
            pos = command_end
            continue

        definitions.append(definition)
        pos = max(definition.end, command_end)
    return definitions


def collect_latex_definition_spans(
    tex_content: str,
    *,
    is_commented: Callable[[int], bool] | None = None,
) -> list[tuple[int, int]]:
    return merge_spans(
        [
            (definition.start, definition.end)
            for definition in collect_latex_definitions(
                tex_content, is_commented=is_commented
            )
        ]
    )


__all__ = [
    "LatexDefinition",
    "collect_latex_definition_spans",
    "collect_latex_definitions",
]
