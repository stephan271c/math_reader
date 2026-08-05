r"""Conservative expansion of zero-argument environment wrapper macros.

Only aliases whose active definition is exactly a ``\begin{...}`` or
``\end{...}`` for an allowed environment are expanded. This keeps structure
normalization useful without pretending to evaluate arbitrary TeX macros.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Iterable

from doc_processing.latex_utils.statements.types import ALL_ENV_NAMES
from ..syntax.comments import is_position_commented

from ..syntax.definitions import LatexDefinition, collect_latex_definitions
from ..syntax.groups import read_command_name
from ..syntax.math_spans import EQUATION_ENV_NAMES, collect_latex_math_spans
from ..syntax.spans import is_position_in_spans, merge_spans
from .shorthand import shorthand_env_end_replacements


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


@dataclass(frozen=True, slots=True)
class NormalizedLatexSource:
    """Parser text plus a boundary map back to the unmodified source."""

    text: str
    raw_boundaries: tuple[int, ...]
    raw_source_sha256: str
    raw_source_length: int
    normalized_source_sha256: str
    projection_sha256: str
    environment_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.raw_boundaries) != len(self.text) + 1:
            raise ValueError("normalized-to-raw boundary map has the wrong length")
        if self.raw_source_length < 0:
            raise ValueError("normalized source has an invalid raw source length")
        if not self.raw_boundaries or self.raw_boundaries[0] != 0:
            raise ValueError("normalized-to-raw boundary map must start at zero")
        if self.raw_boundaries[-1] != self.raw_source_length:
            raise ValueError(
                "normalized-to-raw boundary map must end at the raw source length"
            )
        previous = -1
        for boundary in self.raw_boundaries:
            if boundary < previous:
                raise ValueError("normalized-to-raw boundary map must be monotone")
            if boundary < 0 or boundary > self.raw_source_length:
                raise ValueError(
                    "normalized-to-raw boundary map exceeds the raw source"
                )
            previous = boundary
        if not self.raw_source_sha256:
            raise ValueError("normalized source requires raw source identity")
        if self.normalized_source_sha256 != _text_sha256(self.text):
            raise ValueError("normalized source identity does not match its text")
        if len(set(self.environment_names)) != len(self.environment_names) or any(
            not name or name != name.strip() for name in self.environment_names
        ):
            raise ValueError("normalized source has an invalid environment registry")
        if self.projection_sha256 != _projection_sha256(
            raw_source_sha256=self.raw_source_sha256,
            normalized_source_sha256=self.normalized_source_sha256,
            raw_boundaries=self.raw_boundaries,
            environment_names=self.environment_names,
        ):
            raise ValueError(
                "normalized-to-raw projection identity does not match its facts"
            )

    def matches_raw_source(self, raw_source: str) -> bool:
        return self.raw_source_length == len(raw_source) and self.raw_source_sha256 == (
            _text_sha256(raw_source)
        )

    def raw_span(self, start: int, end: int) -> tuple[int, int]:
        if start < 0 or end < start or end >= len(self.raw_boundaries):
            raise ValueError("normalized span is out of bounds")
        return self.raw_boundaries[start], self.raw_boundaries[end]


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _projection_sha256(
    *,
    raw_source_sha256: str,
    normalized_source_sha256: str,
    raw_boundaries: tuple[int, ...],
    environment_names: tuple[str, ...],
) -> str:
    payload = json.dumps(
        {
            "environment_names": environment_names,
            "normalized_source_sha256": normalized_source_sha256,
            "raw_boundaries": raw_boundaries,
            "raw_source_sha256": raw_source_sha256,
        },
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
        name = raw_name.strip()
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

    env_name = match.group("env").strip()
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


def _apply_replacements_with_boundaries(
    tex_content: str,
    raw_boundaries: tuple[int, ...],
    replacements: list[tuple[int, int, str]],
) -> tuple[str, tuple[int, ...]]:
    if not replacements:
        return tex_content, raw_boundaries

    parts: list[str] = []
    mapped: list[int] = [raw_boundaries[0]]
    cursor = 0
    for start, end, replacement in replacements:
        parts.append(tex_content[cursor:start])
        mapped.extend(raw_boundaries[cursor + 1 : start + 1])
        parts.append(replacement)
        if replacement:
            mapped.extend([raw_boundaries[start]] * (len(replacement) - 1))
            mapped.append(raw_boundaries[end])
        cursor = end
    parts.append(tex_content[cursor:])
    mapped.extend(raw_boundaries[cursor + 1 :])
    normalized = "".join(parts)
    if len(mapped) != len(normalized) + 1:
        raise AssertionError("normalized source boundary map is inconsistent")
    return normalized, tuple(mapped)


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
    return normalize_latex_structure_aliases_with_map(
        tex_content, environment_names
    ).text


def normalize_latex_structure_aliases_with_map(
    tex_content: str,
    environment_names: Iterable[str] | None = None,
) -> NormalizedLatexSource:
    """Normalize structural aliases while retaining exact raw boundaries."""
    boundaries = tuple(range(len(tex_content) + 1))
    normalized, boundaries = _apply_replacements_with_boundaries(
        tex_content,
        boundaries,
        shorthand_env_end_replacements(tex_content),
    )
    allowed_env_names = _allowed_environment_names(environment_names)
    definitions = collect_latex_definitions(normalized)
    definition_spans = merge_spans(
        [(definition.start, definition.end) for definition in definitions]
    )
    blocked_spans = merge_spans(definition_spans + collect_latex_math_spans(normalized))
    replacements = _collect_alias_replacements(
        normalized,
        definitions,
        blocked_spans,
        allowed_env_names,
    )
    normalized, boundaries = _apply_replacements_with_boundaries(
        normalized, boundaries, replacements
    )
    environment_registry = tuple(
        dict.fromkeys(
            name.strip()
            for name in (environment_names or ALL_ENV_NAMES)
            if name.strip()
        )
    )
    raw_source_sha256 = _text_sha256(tex_content)
    normalized_source_sha256 = _text_sha256(normalized)
    return NormalizedLatexSource(
        text=normalized,
        raw_boundaries=boundaries,
        raw_source_sha256=raw_source_sha256,
        raw_source_length=len(tex_content),
        normalized_source_sha256=normalized_source_sha256,
        projection_sha256=_projection_sha256(
            raw_source_sha256=raw_source_sha256,
            normalized_source_sha256=normalized_source_sha256,
            raw_boundaries=boundaries,
            environment_names=environment_registry,
        ),
        environment_names=environment_registry,
    )


__all__ = [
    "EnvironmentAlias",
    "NormalizedLatexSource",
    "expand_environment_aliases",
    "normalize_latex_structure_aliases",
    "normalize_latex_structure_aliases_with_map",
]
