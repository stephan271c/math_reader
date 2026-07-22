r"""Conservative expansion of zero-argument environment wrapper macros.

Only aliases whose active definition is exactly a ``\begin{...}`` or
``\end{...}`` for an allowed environment are expanded. This keeps structure
normalization useful without pretending to evaluate arbitrary TeX macros.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from doc_processing.latex_utils.statements.types import ALL_ENV_NAMES
from ..syntax.comments import is_position_commented

from ..syntax.definitions import LatexDefinition, collect_latex_definitions
from ..syntax.groups import read_command_name
from ..syntax.math_spans import EQUATION_ENV_NAMES, collect_latex_math_spans
from ..syntax.spans import is_position_in_spans, merge_spans
from .shorthand import normalize_shorthand_env_endings


_ENV_ALIAS_BODY_RE = re.compile(
    r"^\\(?P<kind>begin|end)\s*\{\s*(?P<env>[^{}]+?)\s*\}$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvironmentAlias:
    """Validated zero-argument command alias for an environment boundary."""

    command: str
    kind: str
    env_name: str

    @property
    def replacement(self) -> str:
        return rf"\{self.kind}{{{self.env_name}}}"


def _allowed_environment_names(
    environment_names: Iterable[str] | None,
) -> set[str]:
    names = set(ALL_ENV_NAMES)
    names.update(EQUATION_ENV_NAMES)
    names.add("proof")
    if environment_names is not None:
        names.update(environment_names)

    normalized: set[str] = set()
    for raw_name in names:
        name = raw_name.strip().lower()
        if not name:
            continue
        normalized.add(name)
        if not name.endswith("*"):
            normalized.add(f"{name}*")
    return normalized


def _definition_alias(
    definition: LatexDefinition, allowed_env_names: set[str]
) -> EnvironmentAlias | None:
    if definition.macro_name is None or definition.body is None:
        return None
    if definition.arg_count != 0:
        return None

    match = _ENV_ALIAS_BODY_RE.match(definition.body.strip())
    if match is None:
        return None

    env_name = match.group("env").strip().lower()
    if env_name not in allowed_env_names:
        return None
    return EnvironmentAlias(
        command=definition.macro_name,
        kind=match.group("kind").lower(),
        env_name=env_name,
    )


def _active_alias_for_use(
    definitions: list[LatexDefinition],
    command: str,
    pos: int,
    allowed_env_names: set[str],
) -> EnvironmentAlias | None:
    for definition in reversed(definitions):
        if definition.end > pos or definition.macro_name != command:
            continue
        return _definition_alias(definition, allowed_env_names)
    return None


def _collect_alias_replacements(
    tex_content: str,
    definitions: list[LatexDefinition],
    blocked_spans: list[tuple[int, int]],
    allowed_env_names: set[str],
) -> list[tuple[int, int, str]]:
    replacements: list[tuple[int, int, str]] = []
    pos = 0
    while pos < len(tex_content):
        start = tex_content.find("\\", pos)
        if start < 0:
            break
        if is_position_commented(tex_content, start):
            pos = start + 1
            continue

        command = read_command_name(tex_content, start)
        if command is None:
            pos = start + 1
            continue
        command_name, end = command
        pos = end

        if is_position_in_spans(blocked_spans, start):
            continue

        alias = _active_alias_for_use(
            definitions,
            command_name,
            start,
            allowed_env_names,
        )
        if alias is None:
            continue
        replacements.append((start, end, alias.replacement))
    return replacements


def _apply_replacements(
    tex_content: str, replacements: list[tuple[int, int, str]]
) -> str:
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


def expand_environment_aliases(
    tex_content: str,
    environment_names: Iterable[str] | None = None,
) -> str:
    """Expand recognized environment aliases outside definitions and math."""
    allowed_env_names = _allowed_environment_names(environment_names)
    definitions = collect_latex_definitions(tex_content)
    definition_spans = merge_spans(
        [(definition.start, definition.end) for definition in definitions]
    )
    blocked_spans = merge_spans(
        definition_spans + collect_latex_math_spans(tex_content)
    )
    replacements = _collect_alias_replacements(
        tex_content,
        definitions,
        blocked_spans,
        allowed_env_names,
    )
    return _apply_replacements(tex_content, replacements)


def normalize_latex_structure_aliases(
    tex_content: str,
    environment_names: Iterable[str] | None = None,
) -> str:
    normalized = normalize_shorthand_env_endings(tex_content)
    return expand_environment_aliases(normalized, environment_names)


__all__ = [
    "EnvironmentAlias",
    "expand_environment_aliases",
    "normalize_latex_structure_aliases",
]
